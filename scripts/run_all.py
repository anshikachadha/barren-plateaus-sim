"""Command-line entry point for the Section 7 experiment sweeps."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments import run_experiments


def main() -> None:
    """Run the smoke grid or the full Section 7 grid."""
    parser = argparse.ArgumentParser(
        description="Run the barren-plateau experiment sweeps."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use M=20 and N=[4, 6, 8]. The depth sweep stays at N=8.",
    )
    args = parser.parse_args()
    run_experiments(smoke=args.smoke, output_dir=ROOT / "data")


if __name__ == "__main__":
    main()
