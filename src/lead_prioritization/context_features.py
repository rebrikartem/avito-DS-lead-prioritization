from __future__ import annotations

import numpy as np
import pandas as pd

from .features import EVENT_TYPES

CONTEXT_VALUES = tuple(f"c{i:02d}" for i in range(1, 9))


def _events_known_at_assignment(assignments: pd.DataFrame,
                                events: pd.DataFrame) -> pd.DataFrame:

    keys = assignments[["lead_id", "assignment_ts"]].copy()
    keys["assignment_ts"] = pd.to_datetime(keys["assignment_ts"])

    filtered = events.merge(keys, on="lead_id", how="inner", validate="many_to_one")
    filtered["event_ts"] = pd.to_datetime(filtered["event_ts"])

    return filtered[filtered["event_ts"] < filtered["assignment_ts"]].copy()


def _most_frequent_value(events: pd.DataFrame, column: str) -> pd.Series:
    counts = (
        events.dropna(subset=[column])
        .groupby(["lead_id", column]).size().rename("count").reset_index()
    )

    counts["tie_breaker"] = counts[column].astype(str)
    counts = counts.sort_values(
        ["lead_id", "count", "tie_breaker"], ascending=[True, False, True]
    )

    return counts.drop_duplicates("lead_id").set_index("lead_id")[column]


def _entropy(events: pd.DataFrame, column: str) -> pd.Series:
    counts = events.dropna(subset=[column]).groupby(["lead_id", column]).size()
    probability = counts / counts.groupby(level=0).transform("sum")

    return (-(probability * np.log(probability))).groupby(level=0).sum()


def build_context_interactions(assignments: pd.DataFrame,
                               events: pd.DataFrame) -> pd.DataFrame:

    events = _events_known_at_assignment(assignments, events)
    ordered = events.sort_values(["lead_id", "event_ts"]).copy()
    result = pd.DataFrame(index=pd.Index(assignments["lead_id"], name="lead_id"))

    first = ordered.groupby("lead_id", sort=False).head(1).set_index("lead_id")
    result["prod_first_event_type"] = first["event_type"]
    result["prod_first_ctx_seq"] = first["ctx_seq"]
    result["prod_first_src_slot"] = first["src_slot"].astype("Int64").astype(str)
    result["prod_mode_event_type"] = _most_frequent_value(events, "event_type")
    result["prod_mode_ctx_seq"] = _most_frequent_value(events, "ctx_seq")
    result["prod_mode_src_slot"] = (
        _most_frequent_value(events, "src_slot").astype("Int64").astype(str)
    )

    for column, short_name in (("event_type", "type"), ("ctx_seq", "ctx"),
                               ("src_slot", "slot")):
        result[f"prod_{short_name}_entropy"] = _entropy(events, column)
        previous = ordered.groupby("lead_id")[column].shift()
        switched = previous.notna() & ordered[column].ne(previous)
        result[f"prod_{short_name}_switches"] = switched.groupby(ordered.lead_id).sum()
        result[f"prod_{short_name}_switch_rate"] = (
            result[f"prod_{short_name}_switches"]
            / (ordered.groupby("lead_id").size() - 1).clip(lower=1)
        )

    cross = events[
        events["ctx_seq"].isin(CONTEXT_VALUES)
        & events["event_type"].isin(EVENT_TYPES)
    ].copy()
    cross["type_ctx"] = cross["event_type"].astype(str) + "__" + cross["ctx_seq"].astype(str)

    expected = [f"{event_type}__{ctx}" for event_type in EVENT_TYPES for ctx in CONTEXT_VALUES]
    counts = cross.groupby(["lead_id", "type_ctx"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=expected, fill_value=0)
    counts.columns = [f"prod_type_ctx__{value}_count" for value in counts.columns]

    result = result.join(counts, how="left")

    count_columns = [
        column for column in result
        if column.endswith("_count") or column.endswith("_switches")
    ]
    result[count_columns] = result[count_columns].fillna(0)

    return result.reset_index()
