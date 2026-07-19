from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SolutionConfig:
    """Конфиг гиперпараметров для модели"""

    random_seed: int = 42
    final_iterations: int = 1044
    validation_iterations: int = 1100
    validation_days: int = 7
    early_stopping_rounds: int = 180
    learning_rate: float = 0.04
    depth: int = 5
    l2_leaf_reg: float = 8.0
    random_strength: float = 1.5
    subsample: float = 0.75
    boosting_type: str = "Plain"

    def catboost_params(self, iterations: int) -> dict:
        params = {
            "iterations": iterations,
            "learning_rate": self.learning_rate,
            "depth": self.depth,
            "l2_leaf_reg": self.l2_leaf_reg,
            "random_strength": self.random_strength,
            "bootstrap_type": "Bernoulli",
            "subsample": self.subsample,
            "loss_function": "Logloss",
            "eval_metric": "PRAUC",
            "random_seed": self.random_seed,
            "allow_writing_files": False,
            "thread_count": -1,
            "verbose": False,
            "boosting_type": self.boosting_type,
        }

        return params
