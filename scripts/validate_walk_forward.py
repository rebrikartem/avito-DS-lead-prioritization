from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from lead_prioritization import LeadPrioritizationPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_DIR / "artifacts" / "validation.json"
    )
    args = parser.parse_args()
    LeadPrioritizationPipeline(args.data_dir).validate(args.output)


if __name__ == "__main__":
    main()
