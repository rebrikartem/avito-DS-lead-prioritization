from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .context_features import build_context_interactions
from .features import add_table_features, build_event_features

TARGET = "target"


@dataclass
class DatasetBundle:
    train: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class FeatureOptions:
    """Флаги для фичей, которые используются в экспериментах"""

    table_features: bool = True
    event_features: bool = True
    advanced_event_features: bool = True
    event_context_counts: bool = True
    context_interactions: bool = True


class DatasetRepository:
    """Класс для работы с исходными данными"""

    REQUIRED_FILES = ("train.csv", "test.csv", "events.csv")

    def __init__(self, data_dir: Path | str):
        self.data_dir = Path(data_dir).resolve()
        missing = [name for name in self.REQUIRED_FILES if not (self.data_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing in {self.data_dir}: {', '.join(missing)}")

    def read(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train = pd.read_csv(self.data_dir / "train.csv")
        test = pd.read_csv(self.data_dir / "test.csv")
        events = pd.read_csv(self.data_dir / "events.csv")
        if TARGET not in train or TARGET in test:
            raise ValueError("Expected target only in train.csv")
        return train, test, events


class FeatureDatasetBuilder:
    """Класс для создания датасетов с нужными наборами фичей"""

    def __init__(self, repository: DatasetRepository,
                 options: FeatureOptions | None = None):
        self.repository = repository
        self.options = options or FeatureOptions()

    def build(self) -> DatasetBundle:
        raw_train, raw_test, events = self.repository.read()

        combined = pd.concat(
            [raw_train.drop(columns=[TARGET]), raw_test], ignore_index=True
        )

        if self.options.table_features:
            combined = add_table_features(combined)

        if self.options.event_features:
            event_features = build_event_features(
                combined,
                events,
                advanced=self.options.advanced_event_features,
                context_counts=self.options.event_context_counts,
            )

            combined = combined.merge(
                event_features, on="lead_id", how="left", validate="one_to_one"
            )

        if self.options.context_interactions:
            assignments = combined[[
                "lead_id", "assignment_ts", "lead_source", "call_center", "item_price_log"
            ]]

            context_features = build_context_interactions(assignments, events)

            combined = combined.merge(
                context_features, on="lead_id", how="left", validate="one_to_one"
            )

        train = combined.iloc[:len(raw_train)].copy()
        test = combined.iloc[len(raw_train):].copy()
        train[TARGET] = raw_train[TARGET].to_numpy()

        return DatasetBundle(train=train, test=test)
