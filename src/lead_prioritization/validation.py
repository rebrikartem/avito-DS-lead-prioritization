from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import SolutionConfig
from .data import DatasetBundle, TARGET
from .model import LeadPriorityModel, prepare_model_columns


class DailyWalkForwardValidator:
    """Реализация описанной в решении walk-forward стратегии валидации"""

    def __init__(self, config: SolutionConfig):
        self.config = config

    def run(self, bundle: DatasetBundle, output: Path | None = None) -> dict:
        train, test = bundle.train.copy(), bundle.test.copy()
        features, categorical = prepare_model_columns(train, test)
        validation_dates = sorted(train["assignment_date"].unique())[-self.config.validation_days:]
        folds: list[dict] = []

        for validation_date in validation_dates:
            train_part = train[train["assignment_date"] < validation_date].sort_values(
                ["assignment_date", "assignment_ts"]
            )
            validation_part = train[train["assignment_date"] == validation_date].sort_values(
                ["assignment_date", "assignment_ts"]
            )

            model = LeadPriorityModel(self.config, self.config.validation_iterations)
            model.fit(
                train_part, features, categorical,
                validation=validation_part,
                early_stopping_rounds=self.config.early_stopping_rounds,
            )

            prediction = model.predict(validation_part, features)

            fold = {
                "date": str(validation_date),
                "daily_ap": float(average_precision_score(validation_part[TARGET], prediction)),
                "best_iteration": model.best_iteration,
            }
            folds.append(fold)

            print(json.dumps(fold, ensure_ascii=False))

        scores = np.asarray([fold["daily_ap"] for fold in folds])
        iterations = np.asarray([fold["best_iteration"] for fold in folds])

        result = {
            "validation": "7-day expanding walk-forward",
            "feature_count": len(features),
            "categorical_feature_count": len(categorical),
            "folds": folds,
            "daily_ap_mean": float(scores.mean()),
            "daily_ap_std": float(scores.std(ddof=1)),
            "recommended_iterations": int(np.median(iterations)),
        }

        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

        print(json.dumps(result, indent=2, ensure_ascii=False))

        return result
