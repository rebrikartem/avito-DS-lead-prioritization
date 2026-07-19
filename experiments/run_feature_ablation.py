from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from lead_prioritization import FeatureOptions, LeadPrioritizationPipeline  # noqa: E402

FEATURE_SETS = {
    "table_only": FeatureOptions(
        event_features=False, advanced_event_features=False,
        event_context_counts=False, context_interactions=False,
    ),
    "basic_events": FeatureOptions(
        advanced_event_features=False, event_context_counts=False,
        context_interactions=False,
    ),
    "advanced_events": FeatureOptions(
        event_context_counts=False, context_interactions=False,
    ),
    "context_counts": FeatureOptions(context_interactions=False),
    "final_context_interactions": FeatureOptions(),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_set", choices=FEATURE_SETS)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "artifacts")
    args = parser.parse_args()
    output = args.output_dir / f"validation_features_{args.feature_set}.json"
    LeadPrioritizationPipeline(
        args.data_dir, feature_options=FEATURE_SETS[args.feature_set]
    ).validate(output)


if __name__ == "__main__":
    main()
