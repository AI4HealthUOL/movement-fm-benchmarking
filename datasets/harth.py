import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class HARTHDataLoader(UnifiedMemmapDataLoader):
    # Axivity wearables; already in g.
    source_unit = "g"
    n_acc_channels = 3

    _POSITION_TO_COLS = {
        "lower_back": ["back_x", "back_y", "back_z"],
        "thigh":      ["thigh_x", "thigh_y", "thigh_z"],
    }

    def __init__(self, data_path, sensor_position: Optional[str] = None):
        """
        Args:
            sensor_position: 'lower_back' or 'thigh' to emit a 3-channel per-position
                dataset. If None (default), emit both positions concatenated (6 ch).
        """
        if sensor_position is not None and sensor_position not in self._POSITION_TO_COLS:
            raise ValueError(f"sensor_position must be one of {list(self._POSITION_TO_COLS)} or None")
        self.sensor_position = sensor_position
        # Store original activity mapping for reference
        self._original_activity_labels = {
            1: 'walking', 2: 'running', 3: 'shuffling', 4: 'stairs_ascending',
            5: 'stairs_descending', 6: 'standing', 7: 'sitting', 8: 'lying',
            9: 'cycling_sit', 10: 'cycling_stand', 11: 'cycling_sit_inactive',
            12: 'cycling_stand_inactive'
        }
        
        # Create remapped activity labels (0-based consecutive indices)
        # Current dataset labels: [1,2,3,4,5,6,7,8,9,10,11,12] -> Remap to: [0,1,2,3,4,5,6,7] (8 classes)
        # Using only the first 8 most common activities for 8-class model
        self.valid_original_ids = [1, 2, 3, 4, 5, 6, 7, 8]  # walking, running, shuffling, stairs_up, stairs_down, standing, sitting, lying
        self.original_to_remapped = {orig_id: idx for idx, orig_id in enumerate(self.valid_original_ids)}
        self.remapped_to_original = {idx: orig_id for orig_id, idx in self.original_to_remapped.items()}
        
        # Now call parent init after setting up remapping
        ds_name = "harth" if self.sensor_position is None else f"harth_{self.sensor_position}"
        super().__init__(data_path, ds_name)
    
    def _get_activity_labels(self):
        """Return remapped activity labels with consecutive indices"""
        remapped_labels = {}
        for remapped_idx, original_id in self.remapped_to_original.items():
            remapped_labels[remapped_idx] = self._original_activity_labels[original_id]
        return remapped_labels
    
    def _get_sampling_frequency(self) -> float:
        """HARTH uses 50Hz sampling rate."""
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
                       else ['back_x', 'back_y', 'back_z', 'thigh_x', 'thigh_y', 'thigh_z'])

        # Per-frame labels for the entire recording, remapped to contiguous indices.
        frame_labels = df['label'].values
        frame_labels_remapped = np.array(
            [self.original_to_remapped.get(int(label), 0) for label in frame_labels],
            dtype=np.int32,
        )

        return self._make_per_subject_segment(
            data=df[sensor_cols].values.astype(np.float32),
            frame_labels=frame_labels_remapped,
            num_classes=len(self.activity_labels),
            sensor_types='accelerometer,gyroscope',
            sensor_locations='lower_back,thigh',
            unimts_joint_mapping={'lower_back': [0], 'thigh': [6]},
        )

