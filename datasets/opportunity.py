import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class OpportunityDataLoader(UnifiedMemmapDataLoader):
    """
    OPPORTUNITY Activity Recognition Dataset
    Paper: D. Roggen et al. "Collecting complex activity datasets in highly rich networked sensor environments" (INSS 2010)
           R. Chavarriaga et al. "The Opportunity challenge: A benchmark database for on-body sensor-based activity recognition" (PRL 2013)
    Data Source: https://archive.ics.uci.edu/ml/datasets/OPPORTUNITY+Activity+Recognition

    4 subjects, 6 runs each (5 ADL + 1 drill run)
    250 columns: timestamp + sensors (242) + labels (7)
    30Hz sampling rate
    Multiple label tracks: locomotion, mid-level gestures, high-level activities
    7 body-worn IMUs + 12 accelerometers + object/ambient sensors

    Unit note: the OPPORTUNITY paper reports accelerometer values in milli-g.
    If the prep already divides by 1000 set source_unit='g'. Otherwise convert
    via a per-segment 'source_unit': 'milli_g' (not yet added to base.py).
    Verify with inspect_units.py and update accordingly.
    """
    # Verified via prep: the OPPORTUNITY accelerometer columns are in milli-g
    # (resting ||mean|| ~ 896 before conversion). base.py scales the 3 acc
    # channels by 1/1000 to the canonical unit g.
    source_unit = "milli_g"
    n_acc_channels = 3

    # 0-indexed accelerometer column triples in the .dat for each IMU of the
    # 5-IMU challenge subset. Each IMU block is acc(3),gyro(3),mag(3); only the
    # 3 acc columns are kept for the per-position benchmark variants.
    POSITION_ACC_COLS = {
        'back':            [37, 38, 39],
        'right_upper_arm': [50, 51, 52],
        'right_lower_arm': [63, 64, 65],
        'left_upper_arm':  [76, 77, 78],
        'left_lower_arm':  [89, 90, 91],
    }
    # UniMTS joint id per IMU location.
    POSITION_JOINT_MAPPING = {
        'back': [0], 'right_upper_arm': [14], 'right_lower_arm': [16],
        'left_upper_arm': [13], 'left_lower_arm': [15],
    }

    def __init__(self, data_path, label_type='locomotion', position=None):
        """
        Args:
            label_type: 'locomotion', 'ml_gestures', or 'hl_activities'
            position: if set, emit only that IMU's 3 acc channels (one of
                POSITION_ACC_COLS). When None, emit all 5 IMUs' acc+gyro+mag
                (45 channels) in a single segment.
        """
        self.label_type = label_type
        if position is not None and position not in self.POSITION_ACC_COLS:
            raise ValueError(
                f"Invalid position '{position}'. Must be one of: "
                f"{list(self.POSITION_ACC_COLS)}"
            )
        self.position = position
        name = f"opportunity_{label_type}" + (f"_{position}" if position else "")
        super().__init__(data_path, name)

    def _get_activity_labels(self):
        if self.label_type == 'locomotion':
            # Column 244: Locomotion labels
            return {0: 'stand', 1: 'walk', 2: 'sit', 3: 'lie'}
        elif self.label_type == 'ml_gestures':
            # Column 250: Mid-level gestures
            return {
                0: 'open_door_1', 1: 'open_door_2', 2: 'close_door_1', 3: 'close_door_2',
                4: 'open_fridge', 5: 'close_fridge', 6: 'open_dishwasher', 7: 'close_dishwasher',
                8: 'open_drawer_1', 9: 'close_drawer_1', 10: 'open_drawer_2', 11: 'close_drawer_2',
                12: 'open_drawer_3', 13: 'close_drawer_3', 14: 'clean_table', 15: 'drink_cup',
                16: 'toggle_switch'
            }
        else:  # hl_activities
            # Column 245: High-level activities
            return {0: 'relaxing', 1: 'coffee_time', 2: 'early_morning', 3: 'cleanup', 4: 'sandwich_time'}

    def _get_sampling_frequency(self) -> float:
        """OPPORTUNITY uses 30Hz sampling rate."""
        return 30.0

    def _find_subject_paths(self, subjects):
        """One entry per subject: (list_of_run_files, subject_id).

        OPPORTUNITY has 6 runs (.dat files) per subject; we group them so
        _load_subject_data can concatenate the whole subject.
        """
        data_files = list(self.data_path.glob("OpportunityUCIDataset/dataset/*.dat"))
        subj_to_files = {}
        for f in data_files:
            # Filenames look like "S1-ADL1.dat" -> subject id is the digits after 'S'.
            sid = f.stem.split('-')[0][1:]
            if subjects and sid not in [str(s) for s in subjects]:
                continue
            subj_to_files.setdefault(sid, []).append(f)
        return [(sorted(files), sid) for sid, files in sorted(subj_to_files.items())]

    def _load_subject_data(self, subject_files, subject_id):
        """Emit one per-subject segment: all of the subject's runs concatenated,
        with per-frame labels in annotation_data.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here. Concatenating runs introduces signal
        discontinuities at the run boundaries.

        NOTE: raw label values not present in ``label_mapping`` (including the
        OPPORTUNITY 'null' class 0) are dropped, so each segment holds only
        frames belonging to a target class.
        """
        # Channel selection depends on whether a single position was requested.
        if self.position is not None:
            # Per-position variant: just this IMU's 3 acc channels.
            sensor_cols_indices = self.POSITION_ACC_COLS[self.position]
            seg_sensor_types = 'accelerometer'
            seg_sensor_locations = self.position
            seg_joint_mapping = {self.position: self.POSITION_JOINT_MAPPING[self.position]}
        else:
            # Full subset: 5-IMU (BACK, RUA, RLA, LUA, LLA), each acc + gyro + mag.
            sensor_cols_indices = list(range(37, 46)) + list(range(50, 59)) + \
                                  list(range(63, 72)) + list(range(76, 85)) + list(range(89, 98))
            seg_sensor_types = 'accelerometer,gyroscope,magnetometer'
            seg_sensor_locations = 'back,right_upper_arm,right_lower_arm,left_upper_arm,left_lower_arm'
            seg_joint_mapping = {
                'back': [0],              # Lower back/pelvis
                'right_upper_arm': [14],  # Right shoulder
                'right_lower_arm': [16],  # Right elbow
                'left_upper_arm': [13],   # Left shoulder
                'left_lower_arm': [15],   # Left elbow
            }

        # Label column + raw->contiguous mapping depend on the label_type.
        if self.label_type == 'locomotion':
            label_col = 243  # Column 244 (0-indexed)
            # OPPORTUNITY Locomotion legend uses NON-contiguous codes:
            #   1=Stand, 2=Walk, 4=Sit, 5=Lie  (there is no code 3; 0 is null).
            # Map them onto the contiguous activity_labels {0:stand,1:walk,2:sit,3:lie}.
            label_mapping = {1: 0, 2: 1, 4: 2, 5: 3}
        elif self.label_type == 'ml_gestures':
            label_col = 249  # Column 250
            label_mapping = {
                406: 0,    # Open Door 1
                407: 1,    # Open Door 2
                408: 2,    # Close Door 1
                409: 3,    # Close Door 2
                406516: 4, 404516: 5, 406517: 6, 404517: 7, 406520: 8, 404520: 9,
                406505: 10, 404505: 11, 406519: 12, 404519: 13, 408512: 14,
                407521: 15, 405506: 16,
            }
        else:  # hl_activities
            label_col = 244  # Column 245
            label_mapping = {101: 0, 102: 1, 103: 2, 104: 3, 105: 4}

        data_parts, label_parts = [], []
        for dat_path in subject_files:
            try:
                df = pd.read_csv(dat_path, sep=' ', header=None)
            except Exception as e:
                print(f"  Error loading {dat_path.name}: {e}")
                continue

            # Drop rows whose label is NaN; keep the rest concatenated.
            df_valid = df[df[label_col].notna()]
            if len(df_valid) == 0:
                continue
            sensor_cols = [df.columns[i] for i in sensor_cols_indices]
            # OPPORTUNITY has frequent sensor dropouts stored as NaN. Linearly
            # interpolate internal gaps along time and fill the edges (the
            # challenge's recommended handling) so the memmap/mean aren't NaN.
            sensor_df = df_valid[sensor_cols].astype(np.float64).interpolate(
                method="linear", limit_direction="both", axis=0
            )
            arr = sensor_df.values.astype(np.float32)
            raw_labels = df_valid[label_col].values
            # Unmapped codes (the OPPORTUNITY 'null' class 0 and, for locomotion,
            # any stray value) -> -1, then drop those frames rather than folding
            # them into class 0. Folding null into class 0 would silently
            # contaminate the first activity (stand / open_door_1 / relaxing).
            frame_labels = np.array(
                [label_mapping.get(int(l), -1) for l in raw_labels], dtype=np.int32
            )
            # Keep frames with a target label AND finite sensors. The finite check
            # catches any column that was entirely NaN for this run (nothing to
            # interpolate from) so it can't poison the stats.
            keep = (frame_labels >= 0) & np.isfinite(arr).all(axis=1)
            arr = arr[keep]
            frame_labels = frame_labels[keep]
            if len(arr) == 0:
                continue
            data_parts.append(arr)
            label_parts.append(frame_labels)

        if not data_parts:
            print(f"  no usable runs for subject S{subject_id}; skipping")
            return []

        data = np.concatenate(data_parts, axis=0)
        frame_labels = np.concatenate(label_parts, axis=0)

        return self._make_per_subject_segment(
            data=data,
            frame_labels=frame_labels,
            num_classes=len(self.activity_labels),
            sensor_types=seg_sensor_types,
            sensor_locations=seg_sensor_locations,
            unimts_joint_mapping=seg_joint_mapping,
            label_type=self.label_type,
        )


