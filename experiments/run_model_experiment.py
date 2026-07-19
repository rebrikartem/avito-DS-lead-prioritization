from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from lead_prioritization import LeadPrioritizationPipeline, SolutionConfig  # noqa: E402

BASE = SolutionConfig()
MODEL_CONFIGS = {
    "selected_plain": BASE,
    "strong_regularization": replace(
        BASE, depth=4, l2_leaf_reg=16.0, random_strength=2.0, subsample=0.85
    ),
    "ordered_boosting": replace(BASE, boosting_type="Ordered"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_config", choices=MODEL_CONFIGS)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "artifacts")
    args = parser.parse_args()
    output = args.output_dir / f"validation_model_{args.model_config}.json"
    LeadPrioritizationPipeline(
        args.data_dir, config=MODEL_CONFIGS[args.model_config]
    ).validate(output)


if __name__ == "__main__":
    main()
