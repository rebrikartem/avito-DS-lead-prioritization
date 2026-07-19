from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .config import SolutionConfig
from .data import TARGET


def prepare_model_columns(train: pd.DataFrame, test: pd.DataFrame
                          ) -> tuple[list[str], list[str]]:
    """Выбирает нужные колонки и заполняет пропуски в категориальных фичах"""

    excluded = {"lead_id", "user_id", "assignment_ts", "assignment_date", TARGET}
    features = [column for column in train if column in test and column not in excluded]
    categorical = [column for column in features if train[column].dtype == "object"]

    for frame in (train, test):
        for column in categorical:
            frame[column] = frame[column].fillna("__MISSING__").astype(str)

    return features, categorical


class LeadPriorityModel:
    """Обертка над катбустом"""

    def __init__(self, config: SolutionConfig, iterations: int):
        self.estimator = CatBoostClassifier(**config.catboost_params(iterations))

    def fit(self, train: pd.DataFrame, features: list[str], categorical: list[str],
            validation: pd.DataFrame | None = None,
            early_stopping_rounds: int | None = None) -> "LeadPriorityModel":

        kwargs = {}

        if validation is not None:
            kwargs["eval_set"] = (validation[features], validation[TARGET])
            kwargs["early_stopping_rounds"] = early_stopping_rounds

        self.estimator.fit(
            train[features], train[TARGET], cat_features=categorical,
            verbose=False, **kwargs
        )
        return self

    def predict(self, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
        return self.estimator.predict_proba(frame[features])[:, 1]

    @property
    def best_iteration(self) -> int:
        return int(self.estimator.get_best_iteration() + 1)
