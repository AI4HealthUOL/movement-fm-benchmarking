"""
Unified prep driver: rebuild every prepared dataset from raw, with the canonical
unit (g) baked in at prep time. Each position-specific output is an INDEPENDENT
directory with its own memmap — no shared inodes, no symlinks — so the unit
conversion happens exactly once per physical file.

Run on HPC:
    cd /dss/work/zert4934
    python -m datasets.prep_all                       # everything
    python -m datasets.prep_all --only pamap2,sisfall # subset
    python -m datasets.prep_all --skip wisdm,wisdm_v2 # skip
    python -m datasets.prep_all --dry-run             # just print what would happen

After completion every dataset folder contains:
    df_memmap.pkl, memmap.npy, memmap_meta.npz, lbl_itos.pkl, mean.npy, std.npy
    unit.json   <- declares "unit": "g" and the source_unit/scale that was applied

Caveats:
    * Demographic-task datasets are NOT produced here; create them via the
      existing create_all_demographics_datasets.py after this driver completes.
"""
from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


# --- where raw data lives and where to write prepared data ---
RAW_ROOT    = Path("datasets/fm_movement_data/raw_data")      
OUTPUT_ROOT = Path("datasets/fm_movement_data/processed_data")


# Each entry is one independent prepared directory. Position-specific outputs
# are listed separately so each gets its own memmap (no symlinks).
@dataclass
class PrepJob:
    out_name: str                  # subdirectory under OUTPUT_ROOT
    raw_subdir: str                # subdirectory under RAW_ROOT for the raw data
    loader_factory: Callable       # () -> UnifiedMemmapDataLoader, ready to run
    use_annotation: bool = True    # default ON: per-frame labels enable correct
                                   # per-crop label aggregation at training time


def _pamap2(pos: Optional[str]):
    from .pamap2 import PAMAP2DataLoader
    raw = RAW_ROOT / "pamap2+physical+activity+monitoring" / "PAMAP2_Dataset"
    return lambda: PAMAP2DataLoader(data_path=raw, sensor_position=pos)


def _sisfall(binary: bool = False):
    from .sisfall import SisfallDataLoader
    raw = RAW_ROOT / "sisfall_dataset"
    def make():
        return SisfallDataLoader(data_path=raw, binary_classification=binary) \
            if "binary_classification" in SisfallDataLoader.__init__.__code__.co_varnames \
            else SisfallDataLoader(data_path=raw)
    return make


def _kfall(binary: bool = False):
    from .kfall import KFallDataLoader
    raw = RAW_ROOT / "kfall"                           
    return lambda: KFallDataLoader(data_path=raw, binary_classification=binary)


def _simple(loader_cls_name: str, raw_subdir: str, module_name: Optional[str] = None):
    """For datasets whose loader takes only data_path.

    ``module_name`` defaults to ``loader_cls_name.lower()``, but pass it
    explicitly when the module filename doesn't simply equal the lower-cased
    class name (e.g. ``StressedNursesDataLoader`` lives in stressed_nurses.py).
    """
    if module_name is None:
        module_name = loader_cls_name.lower()

    def make():
        from importlib import import_module
        mod = import_module(f"datasets.{module_name}")
        cls = getattr(mod, f"{loader_cls_name}DataLoader")
        return cls(data_path=RAW_ROOT / raw_subdir)
    return make


def _positioned(loader_cls_name: str, raw_subdir: str, position: str):
    """For HARTH / HAR70+ / DualSleep, which take a sensor_position arg."""
    def make():
        from importlib import import_module
        mod = import_module(f"datasets.{loader_cls_name.lower()}")
        cls = getattr(mod, f"{loader_cls_name}DataLoader")
        return cls(data_path=RAW_ROOT / raw_subdir, sensor_position=position)
    return make


def _realworld_pos(pos: str):
    from .realworld_per_position import RealworldPerPositionDataLoader
    raw = RAW_ROOT / "realworld2016_dataset"
    return lambda: RealworldPerPositionDataLoader(data_path=raw, position=pos)


def _wisdm2019(device: str, sensor: str = "accel"):
    from .wisdm2019 import WISDM2019DataLoader
    raw = RAW_ROOT / "wisdm-dataset"
    return lambda: WISDM2019DataLoader(data_path=raw, device=device, sensor=sensor)


JOBS = [
    PrepJob("pamap2_wrist", "pamap2+physical+activity+monitoring", _pamap2("wrist")),
    PrepJob("pamap2_chest", "pamap2+physical+activity+monitoring", _pamap2("chest")),
    PrepJob("pamap2_ankle", "pamap2+physical+activity+monitoring", _pamap2("ankle")),

    PrepJob("harth_thigh",             "harth",     _positioned("HARTH", "harth", "thigh")),
    PrepJob("harth_lower_back",        "harth",     _positioned("HARTH", "harth", "lower_back")),

    PrepJob("har70plus_thigh",         "har70plus", _positioned("HAR70Plus", "har70plus", "thigh")),
    PrepJob("har70plus_lower_back",    "har70plus", _positioned("HAR70Plus", "har70plus", "lower_back")),

    PrepJob("dualsleep_thigh",         "dualsleep", _positioned("DualSleep", "dualsleep", "thigh")),
    PrepJob("dualsleep_lower_back",    "dualsleep", _positioned("DualSleep", "dualsleep", "lower_back")),

    PrepJob("uschad_front_right_hip",  "uschad",    _simple("USCHAD", "uschad")),
    PrepJob("kfall_waist",             "kfall",     _kfall(binary=False)),

    PrepJob("sisfall_waist",           "sisfall",   _sisfall(binary=False)),

    PrepJob("wesad_wrist",             "wesad",     _simple("WESAD", "wesad")),

    PrepJob("wisdm_wrist",             "wisdm-dataset", _wisdm2019("watch", "accel")),
    PrepJob("wisdm_thigh",             "wisdm-dataset", _wisdm2019("phone", "accel")),

    # ----- RealWorld per-position -----
    *[
        PrepJob(f"realworld2016_{pos}", "realworld2016_dataset", _realworld_pos(pos))
        for pos in ("chest", "forearm", "head", "shin", "thigh", "upperarm", "waist")
    ],
]


def run_job(job: PrepJob, dry_run: bool = False) -> None:
    out = OUTPUT_ROOT / job.out_name
    print(f"\n=== {job.out_name} -> {out} ===")
    if dry_run:
        print(f"  (dry-run) would run {job.loader_factory.__name__}, use_annotation={job.use_annotation}")
        return
    out.mkdir(parents=True, exist_ok=True)
    loader = job.loader_factory()
    loader.create_unified_memmap(output_dir=out, use_annotation=job.use_annotation)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="",  help="comma list of out_name prefixes to run")
    ap.add_argument("--skip", default="",  help="comma list of out_name prefixes to skip")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    only = [s.strip() for s in args.only.split(",") if s.strip()]
    skip = [s.strip() for s in args.skip.split(",") if s.strip()]

    selected = []
    for j in JOBS:
        if only and not any(j.out_name.startswith(p) for p in only):
            continue
        if skip and any(j.out_name.startswith(p) for p in skip):
            continue
        selected.append(j)

    print(f"Will prep {len(selected)} datasets under {OUTPUT_ROOT}:\n")
    for j in selected:
        print(f"  {j.out_name}")
    print()

    for j in selected:
        try:
            run_job(j, dry_run=args.dry_run)
        except Exception as e:
            print(f"!!! {j.out_name} FAILED: {e}")
            import traceback; traceback.print_exc()


if __name__ == "__main__":
    main()
