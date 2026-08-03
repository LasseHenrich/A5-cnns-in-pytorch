"""Download EuroSAT and build the processed subset used by Task G."""

import argparse
from pathlib import Path

from cnns.data import prepare_eurosat_subset

_ASSIGNMENT_ROOT = Path(__file__).resolve().parents[1]
_RAW_ROOT = _ASSIGNMENT_ROOT / "data" / "raw"
_PROCESSED_ROOT = _ASSIGNMENT_ROOT / "data" / "processed" / "eurosat-subset"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download EuroSAT and write the processed subset.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=_RAW_ROOT,
        help="Directory for the torchvision download (default: data/raw).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=_PROCESSED_ROOT,
        help="Output directory for split .pt files (default: data/processed/eurosat-subset).",
    )
    args = parser.parse_args()

    prepare_eurosat_subset(args.raw_root, args.out_root)


if __name__ == "__main__":
    main()
