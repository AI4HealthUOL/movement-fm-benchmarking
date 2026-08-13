import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class SisfallDataLoader(UnifiedMemmapDataLoader):
    # SisFall stores ADXL345 readings as 13-bit signed ADC counts at +-16 g range.
    # Conversion to g is (2*16) / (2^13) = 1/256.
    source_unit = "adxl345_13bit_16g"
    n_acc_channels = 3   # first 3 channels are the ADXL345 acc; gyro stays as-is.

    """
    SisFall: A Fall and Movement Dataset
    Paper: A. Sucerquia et al. "SisFall: A Fall and Movement Dataset" (2017)
    Data Source: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5298771/

    38 subjects (23 adults 19-30 years, 15 elderly 60-75 years)
    Waist-worn sensor with 3 sensors:
    - ADXL345 accelerometer (3ch, ±16g)
    - ITG3200 gyroscope (3ch, ±2000°/s)
    - MMA8451Q accelerometer (3ch, ±8g)
    200Hz sampling rate
    19 ADL activities + 15 fall types
    """
    def __init__(self, data_path, binary_classification=False):
        self.binary_classification = binary_classification
        super().__init__(data_path, "sisfall")

        # We only keep the ADXL345 accelerometer (channels 1-3 of the raw .txt;
        # the gyro and the second accelerometer are discarded). The ADXL345 is
        # the ±16 g sensor — chosen over the MMA8451 (±8 g) because fall events
        # routinely exceed ±8 g and clip on the smaller-range device.
        # Raw values are 13-bit ADC counts at full-scale 16 g, which the base
        # loader converts to g via the registered "adxl345_13bit_16g" scale
        # (factor 1/256). n_acc_channels=3 says "all kept channels are acc".
        self.source_unit = "adxl345_13bit_16g"
        self.n_acc_channels = 3

        # SisFall elderly (SE*) subjects perform ADLs only — never the 15 fall
        # activities (F01-F15). With incomplete-class removal ON, those fall
        # classes would be stripped (no subject-universal fall), which also
        # destroys the derived binary fall-detection variant. Keep all classes.
        self.remove_incomplete_classes = False

        # Subject demographics from Readme.txt
        self.subject_info = {
            'SA01': {'age': 26, 'height': 165, 'weight': 53, 'gender': 'F'},
            'SA02': {'age': 23, 'height': 176, 'weight': 58.5, 'gender': 'M'},
            'SA03': {'age': 19, 'height': 156, 'weight': 48, 'gender': 'F'},
            'SA04': {'age': 23, 'height': 170, 'weight': 72, 'gender': 'M'},
            'SA05': {'age': 22, 'height': 172, 'weight': 69.5, 'gender': 'M'},
            'SA06': {'age': 21, 'height': 169, 'weight': 58, 'gender': 'M'},
            'SA07': {'age': 21, 'height': 156, 'weight': 63, 'gender': 'F'},
            'SA08': {'age': 21, 'height': 149, 'weight': 41.5, 'gender': 'F'},
            'SA09': {'age': 24, 'height': 165, 'weight': 64, 'gender': 'M'},
            'SA10': {'age': 21, 'height': 177, 'weight': 67, 'gender': 'M'},
            'SA11': {'age': 19, 'height': 170, 'weight': 80.5, 'gender': 'M'},
            'SA12': {'age': 25, 'height': 153, 'weight': 47, 'gender': 'F'},
            'SA13': {'age': 22, 'height': 157, 'weight': 55, 'gender': 'F'},
            'SA14': {'age': 27, 'height': 160, 'weight': 46, 'gender': 'F'},
            'SA15': {'age': 25, 'height': 160, 'weight': 52, 'gender': 'F'},
            'SA16': {'age': 20, 'height': 169, 'weight': 61, 'gender': 'F'},
            'SA17': {'age': 23, 'height': 182, 'weight': 75, 'gender': 'M'},
            'SA18': {'age': 23, 'height': 181, 'weight': 73, 'gender': 'M'},
            'SA19': {'age': 30, 'height': 170, 'weight': 76, 'gender': 'M'},
            'SA20': {'age': 30, 'height': 150, 'weight': 42, 'gender': 'F'},
            'SA21': {'age': 30, 'height': 183, 'weight': 68, 'gender': 'M'},
            'SA22': {'age': 19, 'height': 158, 'weight': 50.5, 'gender': 'F'},
            'SA23': {'age': 24, 'height': 156, 'weight': 48, 'gender': 'F'},
            'SE01': {'age': 71, 'height': 171, 'weight': 102, 'gender': 'M'},
            'SE02': {'age': 75, 'height': 150, 'weight': 57, 'gender': 'F'},
            'SE03': {'age': 62, 'height': 150, 'weight': 51, 'gender': 'F'},
            'SE04': {'age': 63, 'height': 160, 'weight': 59, 'gender': 'F'},
            'SE05': {'age': 63, 'height': 165, 'weight': 72, 'gender': 'M'},
            'SE06': {'age': 60, 'height': 163, 'weight': 79, 'gender': 'M'},
            'SE07': {'age': 65, 'height': 168, 'weight': 76, 'gender': 'M'},
            'SE08': {'age': 68, 'height': 163, 'weight': 72, 'gender': 'F'},
            'SE09': {'age': 66, 'height': 167, 'weight': 65, 'gender': 'M'},
            'SE10': {'age': 64, 'height': 156, 'weight': 66, 'gender': 'F'},
            'SE11': {'age': 66, 'height': 169, 'weight': 63, 'gender': 'F'},
            'SE12': {'age': 69, 'height': 164, 'weight': 56.5, 'gender': 'M'},
            'SE13': {'age': 65, 'height': 171, 'weight': 72.5, 'gender': 'M'},
            'SE14': {'age': 67, 'height': 163, 'weight': 58, 'gender': 'M'},
            'SE15': {'age': 64, 'height': 150, 'weight': 50, 'gender': 'F'}
        }

    def _get_activity_labels(self):
        if self.binary_classification:
            return {0: 'non_fall', 1: 'fall'}
        else:
            # 34 activities: 19 ADLs (D01-D19) + 15 Falls (F01-F15)
            adl_labels = {
                i: f'D{i+1:02d}' for i in range(19)
            }
            fall_labels = {
                i+19: f'F{i+1:02d}' for i in range(15)
            }
            return {**adl_labels, **fall_labels}

    def _get_sampling_frequency(self) -> float:
        """SisFall uses 200Hz sampling rate."""
        return 200.0

    def _find_subject_paths(self, subjects):
        """One entry per subject: (subject_directory, subject_id).

        SisFall stores one trial file per activity under <subject>/; we group
        them by subject so _load_subject_data can concatenate the whole subject.
        """
        data_files = list(self.data_path.glob("*/*.txt"))
        print(data_files)
        subj_to_dir = {}
        for f in data_files:
            # Filename like "D01_SA01_R01.txt" -> subject id is the middle token.
            sid = f.stem.split('_')[1]
            if subjects and sid not in subjects:
                continue
            subj_to_dir.setdefault(sid, f.parent)
        return [(d, sid) for sid, d in sorted(subj_to_dir.items())]

    def _load_subject_data(self, subject_dir, subject_id):
        """Emit one per-subject segment: all of the subject's trial files
        concatenated, with the per-trial activity label as the per-frame
        annotation.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here. Concatenating trials introduces signal
        discontinuities at the trial boundaries.
        """
        # All 9 raw columns are read for parsing, but only the ADXL345 axes
        # (the first 3) are retained — see __init__ for rationale.
        raw_cols = ['adxl345_x', 'adxl345_y', 'adxl345_z',
                    'itg3200_x', 'itg3200_y', 'itg3200_z',
                    'mma8451_x', 'mma8451_y', 'mma8451_z']
        keep_cols = ['adxl345_x', 'adxl345_y', 'adxl345_z']

        trial_files = sorted(Path(subject_dir).glob(f"*_{subject_id}_*.txt"))
        data_parts, label_parts = [], []
        for trial_path in trial_files:
            # Extract activity code from filename: e.g., "D01_SA01_R01.txt" -> "D01"
            activity_code = trial_path.stem.split('_')[0]
            if activity_code.startswith('D'):
                multiclass_label = int(activity_code[1:]) - 1          # D01->0 ... D19->18
            else:  # F01-F15
                multiclass_label = int(activity_code[1:]) - 1 + 19     # F01->19 ... F15->33
            binary_label = 1 if activity_code.startswith('F') else 0
            frame_label = binary_label if self.binary_classification else multiclass_label

            # Read CSV with comma separator, handling trailing semicolons.
            df = pd.read_csv(trial_path, header=None, sep=',', names=raw_cols)
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].astype(str).str.replace(';', '').str.strip().astype(float)

            arr = df[keep_cols].values.astype(np.float32)
            if len(arr) == 0:
                continue
            data_parts.append(arr)
            label_parts.append(np.full(len(arr), int(frame_label), dtype=np.int32))

        if not data_parts:
            print(f"  no trial files for subject {subject_id}; skipping")
            return []

        data = np.concatenate(data_parts, axis=0)
        frame_labels = np.concatenate(label_parts, axis=0)

        subject_demo = self.subject_info.get(subject_id, {})
        num_classes = 2 if self.binary_classification else len(self._get_activity_labels())

        return self._make_per_subject_segment(
            data=data,
            frame_labels=frame_labels,
            num_classes=num_classes,
            sensor_types='accelerometer_adxl345',
            sensor_locations='waist',
            unimts_joint_mapping={'waist': [0]},  # Map to pelvis/lower back
            subject_age=subject_demo.get('age'),
            subject_gender=subject_demo.get('gender'),
            subject_height=subject_demo.get('height'),
            subject_weight=subject_demo.get('weight'),
            is_elderly=subject_id.startswith('SE'),
        )



