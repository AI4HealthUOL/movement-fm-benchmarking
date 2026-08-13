#!/usr/bin/env python3
"""
Generate realworld2016 per-position datasets for all 7 positions.

Skips positions that already exist in the output base.
Uses RealworldPerPositionDataLoader from datasets package.

NOTE: This is now redundant with `python -m datasets.prep_all --only realworld2016`,
which preps the same 7 per-position variants through the canonical PrepJob flow.
Prefer prep_all.py; this standalone script is kept for ad-hoc single-position runs.

Usage:
    python bin/generate_realworld_positions.py
    python bin/generate_realworld_positions.py --positions head shin upperarm waist
    python bin/generate_realworld_positions.py --dry-run
"""

import sys
import os
import argparse
from pathlib import Path

# Add datasets parent to path
DATASETS_PARENT = "/dss/work/zert4934"
sys.path.insert(0, DATASETS_PARENT)

# Add fm-benchmarking code to path
CODE_DIR = str(Path(__file__).parent.parent)
sys.path.insert(0, CODE_DIR)

from datasets.realworld_per_position import RealworldPerPositionDataLoader

# Raw data location
RAW_DATA_PATH = "/fs/s6k/groups/agaifh/datasets/movement_/realworld2016_dataset"

# Output location (processed_data — the active prepped-data root)
OUTPUT_BASE = "/fs/s6k/groups/agaifh/datasets/movement_/fm_movement_data/processed_data"

ALL_POSITIONS = ['chest', 'head', 'shin', 'thigh', 'upperarm', 'waist', 'wrist']

# Map position names: wrist was originally forearm in the raw data
POSITION_NAME_MAP = {
    'wrist': 'forearm',  # raw data uses 'forearm', we call it 'wrist'
}


def generate_position(position, raw_data_path, output_base, force=False):
    """Generate dataset for a single position."""
    output_dir = Path(output_base) / f"realworld2016_{position}"

    if not force and output_dir.exists() and (output_dir / "df_memmap.pkl").exists():
        print(f"\n{'='*60}")
        print(f"SKIP: {output_dir.name} already exists")
        print(f"{'='*60}")
        return True

    print(f"\n{'='*60}")
    print(f"Generating: realworld2016_{position}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")

    # The loader expects the raw position name (forearm, not wrist)
    raw_position = POSITION_NAME_MAP.get(position, position)

    loader = RealworldPerPositionDataLoader(
        data_path=raw_data_path,
        position=raw_position,
    )
    # Override dataset_name so output files use our naming (e.g. realworld2016_wrist)
    loader.dataset_name = f"realworld2016_{position}"

    df = loader.create_unified_memmap(output_dir=output_dir)

    if df is not None and len(df) > 0:
        print(f"SUCCESS: {len(df)} windows for realworld2016_{position}")
        return True
    else:
        print(f"FAILED: No data for realworld2016_{position}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate realworld2016 per-position datasets")
    parser.add_argument("--positions", nargs="+", default=None,
                        choices=ALL_POSITIONS,
                        help=f"Positions to generate (default: all 7)")
    parser.add_argument("--raw-data", type=str, default=RAW_DATA_PATH,
                        help="Path to raw realworld2016 data")
    parser.add_argument("--output-base", type=str, default=OUTPUT_BASE,
                        help="Base output directory")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing datasets")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done")
    args = parser.parse_args()

    positions = args.positions or ALL_POSITIONS

    if args.dry_run:
        for pos in positions:
            out = Path(args.output_base) / f"realworld2016_{pos}"
            exists = out.exists() and (out / "df_memmap.pkl").exists()
            status = "EXISTS (skip)" if exists and not args.force else "WILL GENERATE"
            print(f"  realworld2016_{pos}: {status}")
        return

    results = {}
    for pos in positions:
        ok = generate_position(pos, args.raw_data, args.output_base, force=args.force)
        results[pos] = ok

    print(f"\n{'='*60}")
    print("Summary:")
    for pos, ok in results.items():
        print(f"  realworld2016_{pos}: {'OK' if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
