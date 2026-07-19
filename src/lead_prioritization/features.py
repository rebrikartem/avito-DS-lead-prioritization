from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_TYPES = ["item_view", "search", "favorite", "chat_open", "call_click"]
WINDOWS = (1, 3, 7, 14, 30)


def add_table_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    hour = pd.to_numeric(out["assignment_hour"], errors="coerce")
    weekday = pd.to_numeric(out["assignment_weekday"], errors="coerce")

    out["hour_sin"], out["hour_cos"] = np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)
    out["weekday_sin"], out["weekday_cos"] = np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7)
    out["missing_count"] = out.isna().sum(axis=1).astype("int16")

    prefixes = sorted({c.rsplit("_", 1)[0] for c in out if c.endswith("_30d")})
    eps = 1.0
    for p in prefixes:
        if all(f"{p}_{w}d" in out for w in (1, 3, 7, 30)):
            out[f"{p}_rate_1d"] = out[f"{p}_1d"]
            out[f"{p}_rate_2_3d"] = (out[f"{p}_3d"] - out[f"{p}_1d"]) / 2
            out[f"{p}_rate_4_7d"] = (out[f"{p}_7d"] - out[f"{p}_3d"]) / 4
            out[f"{p}_rate_8_30d"] = (out[f"{p}_30d"] - out[f"{p}_7d"]) / 23
            out[f"{p}_accel_7_30"] = (out[f"{p}_7d"] / 7) / (out[f"{p}_30d"] / 30 + eps)

    pairs = {
        "favorite_per_view": ("item_favorites_30d", "item_views_30d"),
        "contact_per_view": ("user_contacts_30d", "item_views_30d"),
        "chat_per_contact": ("chat_opens_30d", "user_contacts_30d"),
        "call_per_contact": ("call_clicks_30d", "user_contacts_30d"),
        "answer_rate_30d": ("leadgen_prev_answered_30d", "leadgen_prev_assigned_30d"),
        "positive_rate_30d": ("leadgen_prev_positive_30d", "leadgen_prev_assigned_30d"),
        "positive_per_answer_30d": ("leadgen_prev_positive_30d", "leadgen_prev_answered_30d"),
    }

    for name, (num, den) in pairs.items():
        if num in out and den in out:
            out[name] = out[num] / (out[den] + eps)

    return out


def build_event_features(assignments: pd.DataFrame, events: pd.DataFrame,
                         advanced: bool = False,
                         context_counts: bool = False) -> pd.DataFrame:

    keys = assignments[["lead_id", "assignment_ts"]].copy()
    keys["assignment_ts"] = pd.to_datetime(keys.assignment_ts)

    ev = events.merge(keys, on="lead_id", how="inner", validate="many_to_one")
    ev["event_ts"] = pd.to_datetime(ev.event_ts)
    ev = ev[ev.event_ts < ev.assignment_ts].copy()  # critical anti-leakage filter
    ev["age_days"] = (ev.assignment_ts - ev.event_ts).dt.total_seconds() / 86400
    ev["event_day"] = ev.event_ts.dt.floor("D")

    base = pd.DataFrame(index=pd.Index(assignments.lead_id, name="lead_id"))
    grouped = ev.groupby("lead_id", sort=False)

    base["ev_total"] = grouped.size()
    base["ev_active_days"] = grouped.event_day.nunique()
    base["ev_recency_hours"] = grouped.age_days.min() * 24
    base["ev_span_days"] = grouped.event_ts.agg(lambda x: (x.max()-x.min()).total_seconds()/86400)
    base["ev_price_mean"] = grouped.item_price_log.mean()
    base["ev_price_std"] = grouped.item_price_log.std()
    base["ev_src_slot_nunique"] = grouped.src_slot.nunique()
    base["ev_ctx_seq_nunique"] = grouped.ctx_seq.nunique()

    for event_type in EVENT_TYPES:
        part = ev[ev.event_type.eq(event_type)]
        g = part.groupby("lead_id", sort=False)
        base[f"ev_{event_type}_total"] = g.size()
        base[f"ev_{event_type}_recency_h"] = g.age_days.min() * 24
        for window in WINDOWS:
            base[f"ev_{event_type}_{window}d"] = part[part.age_days <= window].groupby("lead_id").size()

    last = ev.sort_values("event_ts").groupby("lead_id").tail(1).set_index("lead_id")
    base["ev_last_type"] = last.event_type
    base["ev_last_ctx_seq"] = last.ctx_seq
    base["ev_last_src_slot"] = last.src_slot.astype("Int64").astype(str)

    if context_counts:
        context_frames = []
        for column, prefix in (("ctx_seq", "ctx"), ("src_slot", "slot")):
            counts = ev.groupby(["lead_id", column]).size().unstack(fill_value=0)
            counts = counts.reindex(sorted(counts.columns, key=str), axis=1)

            def token(value):
                if isinstance(value, (int, float, np.integer, np.floating)):
                    if np.isfinite(value) and float(value).is_integer():
                        return str(int(value))
                return str(value).replace(".", "_").replace(" ", "_")

            counts.columns = [
                f"ev3_{prefix}_{token(value)}_count" for value in counts.columns
            ]
            context_frames.append(counts)
        base = base.join(pd.concat(context_frames, axis=1), how="left").copy()

    if advanced:
        age_hours = ev["age_days"] * 24
        for event_type in EVENT_TYPES:
            part = ev[ev.event_type.eq(event_type)]
            part_hours = part.age_days * 24
            for hours in (1, 6, 12):
                base[f"ev2_{event_type}_{hours}h"] = (
                    part[part_hours <= hours].groupby("lead_id").size()
                )

            for half_life_h in (6, 24, 72, 168):
                weights = np.exp2(-part_hours / half_life_h)
                base[f"ev2_{event_type}_decay_{half_life_h}h"] = (
                    weights.groupby(part.lead_id).sum()
                )

        for event_type in EVENT_TYPES:
            base[f"ev2_{event_type}_share"] = (
                base[f"ev_{event_type}_total"] / (base["ev_total"] + 1.0)
            )

        intent_weights = {"item_view": 0.2, "search": 0.1, "favorite": 1.0,
                          "chat_open": 2.0, "call_click": 2.0}

        for window in (1, 3, 7, 30):
            base[f"ev2_intent_{window}d"] = sum(
                weight * base[f"ev_{event_type}_{window}d"].fillna(0)
                for event_type, weight in intent_weights.items()
            )

        ordered = ev.sort_values(["lead_id", "event_ts"]).copy()
        ordered["gap_h"] = ordered.groupby("lead_id").event_ts.diff().dt.total_seconds() / 3600
        gaps = ordered.groupby("lead_id").gap_h
        base["ev2_gap_last_h"] = ordered.groupby("lead_id").gap_h.last()
        base["ev2_gap_mean_h"] = gaps.mean()
        base["ev2_gap_median_h"] = gaps.median()
        base["ev2_session_count"] = (
            ordered.gap_h.isna() | ordered.gap_h.gt(0.5)
        ).groupby(ordered.lead_id).sum()
        base["ev2_events_per_session"] = base.ev_total / (base.ev2_session_count + 1.0)

        seq = ordered.groupby("lead_id").tail(3).copy()
        seq["reverse_pos"] = seq.groupby("lead_id").cumcount(ascending=False) + 1
        seq_wide = seq.pivot(index="lead_id", columns="reverse_pos", values="event_type")
        for pos in (2, 3):
            if pos in seq_wide:
                base[f"ev2_last_type_{pos}"] = seq_wide[pos]

        if 1 in seq_wide and 2 in seq_wide:
            base["ev2_last_pair"] = seq_wide[2].fillna("NA") + ">" + seq_wide[1].fillna("NA")

        assignment_price = assignments.set_index("lead_id")["item_price_log"]
        base["ev2_last_price_delta"] = last.item_price_log - assignment_price
        base["ev2_mean_price_delta"] = base.ev_price_mean - assignment_price

    count_cols = [c for c in base if c.startswith("ev_") and (c.endswith("d") or c.endswith("total") or c.endswith("nunique") or c == "ev_active_days")]
    base[count_cols] = base[count_cols].fillna(0)

    if advanced:
        advanced_counts = [c for c in base if c.startswith("ev2_") and
                           (c.endswith("h") or c.endswith("session_count"))]
        base[advanced_counts] = base[advanced_counts].fillna(0)

    if context_counts:
        context_count_cols = [c for c in base if c.startswith("ev3_")]
        base[context_count_cols] = base[context_count_cols].fillna(0)
    return base.reset_index()
