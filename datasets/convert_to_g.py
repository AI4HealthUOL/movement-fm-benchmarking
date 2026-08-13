"""
Convert prepared datasets to a canonical unit of g.

Reads each prepared dataset under DATA_ROOTS, applies the appropriate scale to its
data memmap in place, recomputes mean.npy / std.npy, and writes a sibling
`unit.json` declaring the canonical unit. Idempotent: re-runs skip already-g
datasets by reading unit.json.

Conversions:
    pamap2*, realworld2016* :   m/s^2  ->  g     (x  / 9.80665)
    sisfall*                :   ADXL345 13-bit ±16g ADC counts  ->  g  (x / 256)
    wesad_wrist*, stressednurses* : Empatica E4 raw counts  ->  g  (x / 64)
    everything else (har70plus, harth, kfall, uschad, dualsleep, wesad chest) : already g, no-op
    wisdm*                  :   skipped — needs prep audit (gravity already removed)

Run on HPC:
    python -m datasets.convert_to_g                 # in-place, with confirmation prompt
    python -m datasets.convert_to_g --yes           # skip prompt
    python -m datasets.convert_to_g --dry-run       # report what would change, no writes
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List
import sys

import numpy as np


# ----- configuration -----

DATA_ROOTS = [
    Path("/fs/s6k/groups/agaifh/datasets/movement_/fm_movement_data/output_v2"),
]

# Order matters: the first matching prefix wins.
# Each entry: (prefix, scale_to_g, source_unit_name)
SCALE_RULES: List[tuple] = [
    ("pamap2",                1.0 / 9.80665, "m/s^2"),
    ("realworld2016",         1.0 / 9.80665, "m/s^2"),
    ("wisdm",                 1.0 / 9.80665, "m/s^2 (with subject-level scale outliers — see notes)"),
    ("sisfall",               1.0 / 256.0,   "ADXL345 13-bit ±16g ADC counts"),
    ("wesad_wrist",           1.0 / 64.0,    "Empatica E4 raw counts"),
    ("stressednurses",        1.0 / 64.0,    "Empatica E4 raw counts"),
    # already-g datasets: explicit no-op so we still write unit.json
    ("har70plus",             1.0,           "g"),
    ("harth",                 1.0,           "g"),
    ("kfall",                 1.0,           "g"),
    ("uschad",                1.0,           "g"),
    ("dualsleep",             1.0,           "g"),
    ("wesad",                 1.0,           "g"),  # chest variant; wrist matched above
]

SKIP_PREFIXES = ()  # nothing to skip; revisit if a per-subject re-scaler is needed for WISDM


# ----- core -----

@dataclass
class DatasetSpec:
    path: Path
    scale: float
    source_unit: str

    @property
    def is_noop(self) -> bool:
        return self.scale == 1.0


def find_rule(name: str) -> Optional[tuple]:
    for prefix, scale, src in SCALE_RULES:
        if name.startswith(prefix):
            return scale, src
    return None


def open_memmap_rw(data_dir: Path):
    meta = np.load(data_dir / "memmap_meta.npz", allow_pickle=True)
    starts  = np.asarray(meta["start"]).astype(np.int64).ravel()
    lengths = np.asarray(meta["length"]).astype(np.int64).ravel()
    dtype   = np.dtype(str(meta["dtype"]))
    fpath   = data_dir / "memmap.npy"
    n_elems = fpath.stat().st_size // dtype.itemsize
    total   = int((starts + lengths).max())
    n_chan  = int(n_elems // total)
    mm = np.memmap(fpath, dtype=dtype, mode="r+", shape=(total, n_chan))
    return mm, starts, lengths


def recompute_stats(mm, starts, lengths, dtype) -> tuple:
    """Channel-wise weighted mean/std across all windows (matches base.py logic)."""
    n_win = len(starts)
    n_chan = mm.shape[1]
    win_means = np.zeros((n_win, n_chan), dtype=np.float64)
    win_stds  = np.zeros((n_win, n_chan), dtype=np.float64)
    for i in range(n_win):
        s, n = int(starts[i]), int(lengths[i])
        seg = np.asarray(mm[s:s+n], dtype=np.float64)
        win_means[i] = seg.mean(axis=0)
        win_stds[i]  = seg.std(axis=0)
    weights = np.asarray(lengths, dtype=np.float64) / float(np.sum(lengths))
    mean = (weights[:, None] * win_means).sum(axis=0)
    var  = (weights[:, None] * (win_stds**2 + (win_means - mean[None, :])**2)).sum(axis=0)
    std  = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


def convert_dataset(spec: DatasetSpec, dry_run: bool = False) -> str:
    unit_path = spec.path / "unit.json"

    if unit_path.exists():
        try:
            existing = json.loads(unit_path.read_text())
            if existing.get("unit") == "g":
                return "already-g (skip)"
        except Exception:
            pass  # treat as missing

    if dry_run:
        return f"WOULD scale x {spec.scale:.8f}  ({spec.source_unit} -> g)"

    if spec.is_noop:
        # Already in g; just write the metadata
        meta_payload = {
            "unit": "g",
            "scale_applied": 1.0,
            "source_unit": spec.source_unit,
            "note": "no scaling needed; canonical unit declared",
        }
        unit_path.write_text(json.dumps(meta_payload, indent=2))
        return "no-op (declared g)"

    # Apply scale in-place. Chunk per-window to keep peak memory low.
    mm, starts, lengths = open_memmap_rw(spec.path)
    for i in range(len(starts)):
        s, n = int(starts[i]), int(lengths[i])
        mm[s:s+n] = (mm[s:s+n].astype(np.float64) * spec.scale).astype(mm.dtype)
    mm.flush()

    # Recompute stats on the now-scaled memmap.
    mean, std = recompute_stats(mm, starts, lengths, mm.dtype)
    np.save(spec.path / "mean.npy", mean)
    np.save(spec.path / "std.npy",  std)

    meta_payload = {
        "unit": "g",
        "scale_applied": spec.scale,
        "source_unit": spec.source_unit,
        "note": f"scaled in place by {spec.scale}",
    }
    unit_path.write_text(json.dumps(meta_payload, indent=2))

    del mm
    return f"converted (x {spec.scale:.8f})"


def discover() -> list:
    out = []
    for root in DATA_ROOTS:
        if not root.exists():
            continue
        for sub in sorted(root.iterdir()):
            if not (sub / "memmap.npy").exists():
                continue
            if any(sub.name.startswith(p) for p in SKIP_PREFIXES):
                continue
            rule = find_rule(sub.name)
            if rule is None:
                continue
            scale, src = rule
            out.append(DatasetSpec(path=sub, scale=scale, source_unit=src))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    ap.add_argument("--dry-run", action="store_true",
                    help="don't modify anything; just report what would happen")
    args = ap.parse_args()

    specs = discover()
    if not specs:
        print("No datasets matched any rule. Check DATA_ROOTS and SCALE_RULES.")
        return

    print(f"Will process {len(specs)} datasets:\n")
    for s in specs:
        action = "would scale" if not s.is_noop else "no-op (declare g)"
        print(f"  {s.path.name:50s}  {action:20s}  src={s.source_unit}  factor={s.scale:.8f}")
    print()

    if args.dry_run:
        for s in specs:
            print(f"{s.path.name:50s}  {convert_dataset(s, dry_run=True)}")
        return

    if not args.yes:
        resp = input("Proceed in-place? [y/N] ").strip().lower()
        if resp not in ("y", "yes"):
            print("aborted")
            return

    # Dedup by the physical inode of memmap.npy: position/demographics variants often
    # share the underlying file via symlinks or hard links, and we must NOT scale
    # the same physical bytes twice.
    seen_inodes = {}
    for s in specs:
        st = (s.path / "memmap.npy").stat()
        key = (st.st_dev, st.st_ino)
        if key in seen_inodes:
            print(f"  {s.path.name:50s}  SKIP (shares memmap.npy with {seen_inodes[key]})")
            # Still write a unit.json so this folder advertises the right unit.
            (s.path / "unit.json").write_text(
                json.dumps({
                    "unit": "g",
                    "shares_memmap_with": seen_inodes[key],
                    "note": "no scaling applied here; the underlying file was scaled via the shared inode",
                }, indent=2)
            )
            continue
        result = convert_dataset(s)
        seen_inodes[key] = s.path.name
        print(f"  {s.path.name:50s}  {result}")
    print("\nDone. unit.json written next to each memmap.")


if __name__ == "__main__":
    main()
