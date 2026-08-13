import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class USCHADDataLoader(UnifiedMemmapDataLoader):
    '''
    Dataset access: https://sipi.usc.edu/had/
    orig_paper: https://sipi.usc.edu/had/mi_ubicomp_sagaware12.pdf
    '''
    # MotionNode IMU; already in g.
    source_unit = "g"
    n_acc_channels = 3

    def __init__(self, data_path):
        super().__init__(data_path, "uschad")
        
        # Device configuration from readme
        self.device_config = {
            'device_type': 'MotionNode',
            'sampling_rate': 100,  # Hz
            'accelerometer_range': '+-6g',
            'gyroscope_range': '+-500dps',
            'version': '1.0'
        }
    
    def _get_activity_labels(self):
        return {1: "Walking Forward", 2: "Walking Left", 3: "Walking Right",
                4: "Walking Upstairs", 5: "Walking Downstairs", 6: "Running Forward",
                7: "Jumping Up", 8: "Sitting", 9: "Standing", 10: "Sleeping",
                11: "Elevator Up", 12: "Elevator Down"}
    
    def _get_sampling_frequency(self) -> float:
        """USCHAD uses 100Hz sampling rate."""
        return 100.0
    
    def _find_subject_paths(self, subjects):
        if subjects is None:
            subjects = list(range(1, 15))
        
        paths = []
        for subject_id in subjects:
            for pattern in [f"Subject{subject_id}", f"Subject{subject_id:02d}"]:
                subject_dir = self.data_path / pattern
                if subject_dir.exists():
                    paths.append((subject_dir, str(subject_id)))
                    break
        return paths
    
    def _load_subject_data(self, subject_path, subject_id):
        """Emit one per-subject segment: all of the subject's activity/trial .mat
        files concatenated, with the per-trial activity index (0-11) as the
        per-frame annotation.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here. Concatenating trials introduces signal
        discontinuities at the trial boundaries.
        """
        data_parts, label_parts = [], []
        subject_metadata = {}

        for activity_id in range(1, 13):
            for trial_id in range(1, 6):
                mat_file = subject_path / f"a{activity_id}t{trial_id}.mat"
                if not mat_file.exists():
                    continue
                try:
                    data, metadata = self._load_mat_file(mat_file)
                except Exception as e:
                    print(f"  Error loading {mat_file}: {e}")
                    continue

                arr = np.asarray(data, dtype=np.float32)
                if len(arr) == 0:
                    continue
                # Remap activity_id 1-12 -> 0-11; constant for the whole trial.
                remapped_activity_id = activity_id - 1
                data_parts.append(arr)
                label_parts.append(np.full(len(arr), remapped_activity_id, dtype=np.int32))
                if not subject_metadata:
                    subject_metadata = metadata  # demographics are subject-level

        if not data_parts:
            print(f"  no .mat files for subject {subject_id}; skipping")
            return []

        data = np.concatenate(data_parts, axis=0)
        # Keep only the 3 acc axes; gyro is dropped to match the rest of the
        # benchmark (every dataset emits 3 acc channels per body position).
        if data.ndim == 2 and data.shape[1] > 3:
            data = data[:, :3]
        frame_labels = np.concatenate(label_parts, axis=0)

        height = self._extract_numeric_value(subject_metadata.get('height', 0))
        weight = self._extract_numeric_value(subject_metadata.get('weight', 0))
        bmi = round(weight / ((height / 100.0) ** 2), 2) if height > 0 and weight > 0 else 0.0

        return self._make_per_subject_segment(
            data=data,
            frame_labels=frame_labels,
            num_classes=len(self.activity_labels),
            sensor_types='accelerometer',
            unimts_joint_mapping={'front_right_hip': [6]},  # Front right hip to right thigh (6)
            accelerometer_unit='g',
            gyroscope_unit='dps',
            device_type=self.device_config['device_type'],
            accelerometer_range=self.device_config['accelerometer_range'],
            gyroscope_range=self.device_config['gyroscope_range'],
            subject_age=int(self._extract_numeric_value(subject_metadata.get('age', 0))),
            subject_height=height,
            subject_weight=weight,
            subject_bmi=bmi,
        )
    
    def _load_mat_file(self, file_path):
        from scipy.io import loadmat
        mat_data = loadmat(file_path)
        
        # Extract metadata from mat file according to readme
        metadata = {}
        
        # Extract metadata fields as specified in readme
        metadata['title'] = mat_data.get('title', [''])[0] if 'title' in mat_data else 'USC Human Motion Database'
        metadata['version'] = mat_data.get('version', [''])[0] if 'version' in mat_data else '1.0'
        metadata['date'] = mat_data.get('date', [''])[0] if 'date' in mat_data else ''
        metadata['subject_number'] = self._extract_numeric_value(mat_data.get('subject_number', [0])[0] if 'subject_number' in mat_data else 0)
        metadata['age'] = self._extract_numeric_value(mat_data.get('age', [0])[0] if 'age' in mat_data else 0)
        metadata['height'] = self._extract_numeric_value(mat_data.get('height', [0])[0] if 'height' in mat_data else 0)
        metadata['weight'] = self._extract_numeric_value(mat_data.get('weight', [0])[0] if 'weight' in mat_data else 0)
        metadata['activity_name'] = mat_data.get('activity_name', [''])[0] if 'activity_name' in mat_data else ''
        metadata['activity_number'] = self._extract_numeric_value(mat_data.get('activity_number', [0])[0] if 'activity_number' in mat_data else 0)
        metadata['trial_number'] = self._extract_numeric_value(mat_data.get('trial_number', [0])[0] if 'trial_number' in mat_data else 0)
        metadata['sensor_location'] = mat_data.get('sensor_location', [''])[0] if 'sensor_location' in mat_data else ''
        metadata['sensor_orientation'] = mat_data.get('sensor_orientation', [''])[0] if 'sensor_orientation' in mat_data else ''
        
        # Extract sensor readings
        if 'sensor_readings' in mat_data:
            sensor_data = mat_data['sensor_readings']
        else:
            # Fallback to largest numeric array
            available_keys = [k for k in mat_data.keys() if not k.startswith('__')]
            data_candidates = []
            for key in available_keys:
                candidate = mat_data[key]
                if isinstance(candidate, np.ndarray) and candidate.dtype.kind in ['i', 'f']:
                    if len(candidate.shape) == 2 and candidate.shape[0] > 1:
                        data_candidates.append((key, candidate))
            
            if not data_candidates:
                raise ValueError("No suitable numeric data found")
            
            _, sensor_data = max(data_candidates, key=lambda x: x[1].size)
        
        return sensor_data, metadata
    
    def _extract_numeric_value(self, value):
        """Extract numeric value from string or return as is if already numeric."""
        if isinstance(value, (int, float)):
            return float(value)
        elif isinstance(value, (str, np.str_)):
            # Handle string values like "164cm", "25kg", "25years", etc.
            import re
            value_str = str(value)
            # Extract numeric part using regex
            match = re.search(r'(\d+\.?\d*)', value_str)
            if match:
                return float(match.group(1))
            else:
                return 0.0
        else:
            return 0.0


