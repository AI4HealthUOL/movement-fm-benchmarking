import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class DualSleepDataLoader(UnifiedMemmapDataLoader):
    # DualSleep (HUNT4-derived) is already in g.
    source_unit = "g"
    n_acc_channels = 3

    _POSITION_TO_COLS = {
        "lower_back": ["back_x", "back_y", "back_z"],
        "thigh":      ["thigh_x", "thigh_y", "thigh_z"],
    }

    def __init__(self, data_path, sensor_position: Optional[str] = None):
        """
        Args:
            sensor_position: 'lower_back' or 'thigh' to emit a 3-channel acc-only
                per-position dataset. If None (default), emit both positions
                concatenated plus temperature (8 ch). Temperature stays in the
                combined output regardless of unit conversion (n_acc_channels=3 still
                covers the per-position case; combined case ignores conversion for
                the temperature channels since the data is already in g).
        """
        if sensor_position is not None and sensor_position not in self._POSITION_TO_COLS:
            raise ValueError(f"sensor_position must be one of {list(self._POSITION_TO_COLS)} or None")
        self.sensor_position = sensor_position
        ds_name = "dualsleep" if sensor_position is None else f"dualsleep_{sensor_position}"
        super().__init__(data_path, ds_name)
    
    def _get_activity_labels(self):
        # Remapped to contiguous indices 0-5
        return {
            0: 'wake',
            1: 'non_rem1',
            2: 'non_rem2',
            3: 'non_rem3',
            4: 'rem',
            5: 'movement'
        }
    
    def _remap_labels(self, original_labels):
        """Remap original labels 81-86 to 0-5."""
        mapping = {81: 0, 82: 1, 83: 2, 84: 3, 85: 4, 86: 5}
        return np.array([mapping.get(label, 0) for label in original_labels])
    
    def _get_sampling_frequency(self) -> float:
        """DualSleep uses 50Hz sampling rate (downsampled from 100Hz)."""
        return 50.0
    
    def _find_subject_paths(self, subjects):
        csv_files = list(self.data_path.glob("*.csv"))
        if subjects:
            csv_files = [f for f in csv_files if f.stem in subjects]
        return [(f, f.stem) for f in csv_files]
    
    def _load_subject_data(self, subject_path, subject_id):
        """Emit one per-subject segment: the whole recording with per-frame labels.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here.
        """
        df = pd.read_csv(subject_path)
        sensor_cols = (self._POSITION_TO_COLS[self.sensor_position]
                       if self.sensor_position is not None
                       else ['back_x', 'back_y', 'back_z', 'thigh_x', 'thigh_y', 'thigh_z', 'back_temp', 'thigh_temp'])

        # Per-frame labels for the entire recording, remapped from 81-86 to 0-5.
        frame_labels_remapped = self._remap_labels(df['label'].values).astype(np.int32)

        return self._make_per_subject_segment(
            data=df[sensor_cols].values.astype(np.float32),
            frame_labels=frame_labels_remapped,
            num_classes=len(self.activity_labels),
            sensor_types='accelerometer,temperature',
            sensor_locations='lower_back,thigh',
            unimts_joint_mapping={'lower_back': [0], 'thigh': [6]},
            accelerometer_unit='g',
            temperature_unit='celsius',
            annotation_method='PSG_AASM_30s_epochs',
            annotation_epoch_seconds=30,
        )


