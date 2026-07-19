from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import SolutionConfig
from .data import DatasetRepository, FeatureDatasetBuilder, FeatureOptions
from .model import LeadPriorityModel, prepare_model_columns
from .validation import DailyWalkForwardValidator


class LeadPrioritizationPipeline:
    """Класс который объединяет в себе подготовку данных, валидацию модели и финальный предикт"""

    def __init__(self, data_dir: Path | str, config: SolutionConfig | None = None,
                 feature_options: FeatureOptions | None = None):
        self.config = config or SolutionConfig()
        self.builder = FeatureDatasetBuilder(
            DatasetRepository(data_dir), options=feature_options
        )

    def validate(self, output: Path | None = None) -> dict:
        return DailyWalkForwardValidator(self.config).run(self.builder.build(), output)

    def create_submission(self, output: Path | str) -> pd.DataFrame:
        bundle = self.builder.build()
        train, test = bundle.train, bundle.test
        features, categorical = prepare_model_columns(train, test)

        model = LeadPriorityModel(self.config, self.config.final_iterations)
        model.fit(train, features, categorical)

        submission = pd.DataFrame({
            "lead_id": test["lead_id"].astype(str),
            "score": model.predict(test, features),
        })

        self._validate_submission(submission, expected_rows=len(test))

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)

        submission.to_csv(output, index=False)
        print(f"Saved {output} ({len(submission)} rows, {len(features)} features)")

        return submission

    @staticmethod
    def _validate_submission(submission: pd.DataFrame, expected_rows: int) -> None:
        if list(submission.columns) != ["lead_id", "score"]:
            raise ValueError("Submission must contain exactly lead_id and score")

        if len(submission) != expected_rows or not submission["lead_id"].is_unique:
            raise ValueError("Wrong number of rows or duplicate lead_id")

        if submission["score"].isna().any() or not submission["score"].between(0, 1).all():
            raise ValueError("Scores must be non-missing values from 0 to 1")
