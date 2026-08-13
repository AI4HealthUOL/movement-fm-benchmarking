"""
WISDM-2019 (smartphone + smartwatch HAR + biometrics) loader.

Layout under data_path:
    raw/
        phone/{accel,gyro}/data_<pid>_<sensor>_phone.txt
        watch/{accel,gyro}/data_<pid>_<sensor>_watch.txt
    activity_key.txt        (A..S -> activity name, 18 classes, no 'N')

Each row in the .txt files:  pid,activity_code,timestamp_ns,x,y,z;
Accelerometer is reported in m/s^2 (Oxford's preprocessing also divides by 9.81).

The class instance can be configured to emit per-device output:
    WISDM2019DataLoader(data_path, device='watch', sensor='accel')   # 3 channels
    WISDM2019DataLoader(data_path, device='watch', sensor='accel+gyro')  # 6 channels

There are no demographics in the public release; no demographic columns are added.
"""
import sys
from pathlib import Path
from typing import Optional, List, Union
import numpy as np
import pandas as pd

_CODE_DIR = '/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/code'
if _CODE_DIR not in sys.path:
    sys.path.append(_CODE_DIR)

from .base import UnifiedMemmapDataLoader

# A..S minus N -> 18 activities
ACTIVITY_KEY = {
    "A": "walking", "B": "jogging", "C": "stairs", "D": "sitting", "E": "standing",
    "F": "typing", "G": "teeth", "H": "soup", "I": "chips", "J": "pasta",
    "K": "drinking", "L": "sandwich", "M": "kicking", "O": "catch", "P": "dribbling",
    "Q": "writing", "R": "clapping", "S": "folding",
}


class WISDM2019DataLoader(UnifiedMemmapDataLoader):
    """WISDM-2019 (smartwatch / smartphone) loader."""

    def __init__(self, data_path, device: str = "watch", sensor: str = "accel"):
        """
        Args:
            data_path: dir containing raw/{phone,watch}/{accel,gyro}/*.txt
            device: 'watch' or 'phone'
            sensor: 'accel' (3 ch, recommended) or 'accel+gyro' (6 ch, both available)
        """
        assert device in ("watch", "phone")
        assert sensor in ("accel", "accel+gyro")
        self.device = device
        self.sensor = sensor

        # Declarations for base.py's unit-aware writer:
        # accelerometer is in m/s^2; gyro stays as-is (rad/s, no unit conversion).
        self.source_unit = "m/s^2"
        self.n_acc_channels = 3  # always the first 3 channels

        super().__init__(data_path, f"wisdm2019_{device}_{sensor.replace('+', '_')}")

        # WISDM-2019 phone is 20 Hz; watch is 20 Hz. (Per dataset description.)
        self._fs = 20.0

    def _get_activity_labels(self):
        # remap to 0..17 in alphabetical order of A..S minus N
        codes_in_order = [c for c in "ABCDEFGHIJKLMOPQRS"]
        return {i: ACTIVITY_KEY[c] for i, c in enumerate(codes_in_order)}

    def _get_sampling_frequency(self) -> float:
        return self._fs

    def _accel_dir(self) -> Path:
        return self.data_path / "raw" / self.device / "accel"

    def _gyro_dir(self) -> Path:
        return self.data_path / "raw" / self.device / "gyro"

    def _find_subject_paths(self, subjects):
        accel_files = sorted(self._accel_dir().glob(f"data_*_accel_{self.device}.txt"))
        # Extract pid from filename: data_<pid>_accel_<device>.txt
        results = []
        for p in accel_files:
            try:
                pid = p.name.split("_")[1]
            except IndexError:
                continue
            if subjects is None or int(pid) in [int(s) for s in subjects]:
                results.append((p, str(pid)))
        return results

    @staticmethod
    def _read_one(path: Path) -> pd.DataFrame:
        """Read one of the WISDM-2019 .txt files. Trailing ';' on the z column."""
        df = pd.read_csv(
            path, header=None,
            names=["pid", "code", "ts", "x", "y", "z"],
        )
        # z carries a trailing ';' -> strip it
        df["z"] = df["z"].astype(str).str.replace(";", "", regex=False).astype(np.float32)
        df["x"] = df["x"].astype(np.float32)
        df["y"] = df["y"].astype(np.float32)
        return df

    def _load_subject_data(self, subject_path: Path, subject_id: str):
        """Emit one per-subject segment: all of the subject's activity codes
        concatenated, with the per-frame code in annotation_data.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here. Concatenating across activity codes introduces
        signal discontinuities at the code boundaries, the same trade-off PAMAP2
        makes when it concatenates activity-filtered frames.
        """
        codes_in_order = [c for c in "ABCDEFGHIJKLMOPQRS"]
        code_to_idx = {c: i for i, c in enumerate(codes_in_order)}

        df_acc = self._read_one(subject_path)
        if self.sensor == "accel+gyro":
            gyro_path = self._gyro_dir() / subject_path.name.replace("_accel_", "_gyro_")
            if not gyro_path.exists():
                print(f"  no matching gyro for {subject_path.name}; skipping subject")
                return []
            df_gy = self._read_one(gyro_path)

        data_parts = []
        label_parts = []
        for code, dfa in df_acc.groupby("code", sort=False):
            if code not in code_to_idx:
                continue
            label = code_to_idx[code]

            if self.sensor == "accel":
                arr = dfa[["x", "y", "z"]].values.astype(np.float32)
            else:
                # naive index alignment by row -- both files were sampled identically
                # per the WISDM-2019 specification, so the i-th row of each sensor for
                # a given (subject, code) pair is the same physical sample.
                dfg = df_gy[df_gy["code"] == code]
                n = min(len(dfa), len(dfg))
                arr = np.concatenate([
                    dfa[["x", "y", "z"]].values[:n],
                    dfg[["x", "y", "z"]].values[:n],
                ], axis=1).astype(np.float32)

            if len(arr) == 0:
                continue
            data_parts.append(arr)
            label_parts.append(np.full(len(arr), int(label), dtype=np.int32))

        if not data_parts:
            print(f"  no usable activity codes for subject {subject_id}; skipping")
            return []

        data = np.concatenate(data_parts, axis=0)
        frame_labels = np.concatenate(label_parts, axis=0)

        return self._make_per_subject_segment(
            data=data,
            frame_labels=frame_labels,
            num_classes=len(self.activity_labels),
            sensor_types="accelerometer" if self.sensor == "accel" else "accelerometer,gyroscope",
            sensor_locations="wrist" if self.device == "watch" else "phone_pocket",
            sampling_frequency=self._fs,
            # tell base.py what unit this segment is in (so it scales to g)
            source_unit="m/s^2",
        )
