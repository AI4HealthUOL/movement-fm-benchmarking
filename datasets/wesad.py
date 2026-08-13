import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class WESADDataLoader(UnifiedMemmapDataLoader):
    '''
    Dataset access: https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx ; https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html
    orig_paper: https://dl.acm.org/doi/10.1145/3242969.3242985
    '''
    # WESAD wrist data is Empatica E4 (1g = 64 int8 counts).
    # The prep only uses wrist data; chest RespiBAN signals are not exported.
    source_unit = "empatica_e4_int8"
    n_acc_channels = 3

    def __init__(self, data_path):
        super().__init__(data_path, "wesad")
        self.subject_metadata_dict = {}  # Store subject-level metadata
    
    def _get_activity_labels(self):
        return {0: 'neutral', 1: 'stress', 2: 'amusement', 3: 'meditation', 4: 'baseline'}
    
    def _get_sampling_frequency(self) -> float:
        """WESAD uses 64Hz as target sampling rate after interpolation."""
        return 64.0
    
    def _find_subject_paths(self, subjects):
        subject_dirs = [d for d in self.data_path.iterdir() if d.is_dir() and d.name.startswith('S')]
        if subjects:
            subject_dirs = [d for d in subject_dirs if d.name in subjects]
        return [(d, d.name) for d in subject_dirs]

    def _load_subject_metadata(self, subject_dir: Path) -> dict:
        """Load subject metadata from readme.txt file."""
        metadata = {}
        # WESAD uses subject-specific readme files (e.g., S2_readme.txt)
        subject_id = subject_dir.name
        readme_file = subject_dir / f"{subject_id}_readme.txt"

        if not readme_file.exists():
            # Try alternate naming
            readme_file = subject_dir / "readme.txt"
            if not readme_file.exists():
                return metadata

        try:
            with open(readme_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Parse personal information
            lines = content.split('\n')
            for line in lines:
                line = line.strip()
                if ':' in line and not line.startswith('#'):
                    key, value = line.split(':', 1)
                    key = key.strip().lower().replace(' ', '_').replace('(', '').replace(')', '')
                    value = value.strip()

                    # Convert to appropriate types
                    if key in ['age', 'height_cm', 'weight_kg']:
                        try:
                            metadata[key] = int(value)
                        except:
                            metadata[key] = value
                    elif 'coffee' in key or 'sports' in key or 'smoker' in key or 'ill' in key:
                        metadata[key] = value.upper() == 'YES'
                    else:
                        metadata[key] = value

        except Exception as e:
            print(f"Warning: Could not parse metadata for {subject_dir}: {e}")

        return metadata

    def _load_subject_data(self, subject_path, subject_id):
        """Emit one per-subject segment: the whole interpolated recording with
        per-frame labels, frames whose label is outside the valid set dropped.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here.
        """
        pickle_file = subject_path / f"{subject_id}.pkl"
        if not pickle_file.exists():
            return []

        # Load subject demographics from readme file
        subject_metadata = self._load_subject_metadata(subject_path)

        # Store subject-level metadata for later export to metadata.csv
        self.subject_metadata_dict[subject_id] = subject_metadata

        try:
            import pickle
            from scipy.interpolate import interp1d

            with open(pickle_file, 'rb') as f:
                data = pickle.load(f, encoding='latin1')

            # Extract wrist data and labels
            wrist_data = data['signal']['wrist']
            labels = data['label']

            target_rate = 32  # Hz
            label_rate = 700  # Hz
            # ECG, EDA, EMG, TEMP 700 Hz -> measured via RespiBAN Professional
            # EDA 4 Hz, BVP 64 Hz, ACC 32 Hz, TEMP 4 Hz -> measured via Empatica E4

            total_duration = len(labels) / label_rate
            target_length = int(total_duration * target_rate)
            target_time = np.linspace(0, total_duration, target_length)

            # Process each sensor — keep only ACC (3 axes); BVP/EDA/TEMP are
            # non-motion modalities the FM benchmark pipeline doesn't consume.
            combined_data = []
            sensor_rates = {'ACC': 32, 'BVP': 64, 'EDA': 4, 'TEMP': 4}

            for sensor in ['ACC']:
                if sensor not in wrist_data:
                    continue

                sensor_signal = wrist_data[sensor]
                sensor_rate = sensor_rates[sensor]

                sensor_duration = len(sensor_signal) / sensor_rate
                sensor_time = np.linspace(0, sensor_duration, len(sensor_signal))

                common_duration = min(total_duration, sensor_duration)
                target_time_limited = target_time[target_time <= common_duration]

                if sensor == 'ACC' and sensor_signal.ndim > 1:
                    for ch_idx in range(sensor_signal.shape[1]):
                        ch_data = sensor_signal[:, ch_idx]
                        if len(ch_data) > 1:
                            interp_func = interp1d(sensor_time, ch_data,
                                                 kind='linear', bounds_error=False,
                                                 fill_value='extrapolate')
                            interpolated = interp_func(target_time_limited)
                            combined_data.append(interpolated.reshape(-1, 1))
                else:
                    if sensor_signal.ndim > 1:
                        sensor_signal = sensor_signal.flatten()

                    if len(sensor_signal) > 1:
                        interp_func = interp1d(sensor_time, sensor_signal,
                                             kind='linear', bounds_error=False,
                                             fill_value='extrapolate')
                        interpolated = interp_func(target_time_limited)
                        combined_data.append(interpolated.reshape(-1, 1))

            if not combined_data:
                return []

            # Combine all sensor data
            full_data = np.concatenate(combined_data, axis=1).astype(np.float32)

            # Downsample labels to the target rate
            label_downsample_factor = label_rate // target_rate
            downsampled_labels = labels[::label_downsample_factor][:len(full_data)]

            # Ensure same length
            min_length_data = min(len(full_data), len(downsampled_labels))
            full_data = full_data[:min_length_data]
            downsampled_labels = np.asarray(downsampled_labels[:min_length_data]).astype(np.int32)

            # Keep only frames carrying a valid stress label (0..num_classes-1);
            # drop transient / undefined frames. Concatenating the rest mirrors
            # PAMAP2's activity-filter approach.
            num_classes = len(self._get_activity_labels())
            valid = (downsampled_labels >= 0) & (downsampled_labels < num_classes)
            full_data = full_data[valid]
            downsampled_labels = downsampled_labels[valid]

            extra = dict(
                sensor_types='accelerometer',
                sensor_locations='wrist',  # Currently only using wrist data (Empatica E4)
                unimts_joint_mapping={'wrist': [17]},  # Map wrist to left hand joint
                original_device='Empatica_E4',
            )
            if 'age' in subject_metadata:
                extra['subject_age'] = subject_metadata['age']
            if 'height_cm' in subject_metadata:
                extra['subject_height'] = subject_metadata['height_cm']
            if 'weight_kg' in subject_metadata:
                extra['subject_weight'] = subject_metadata['weight_kg']
            if 'gender' in subject_metadata:
                extra['subject_gender'] = subject_metadata['gender']

            return self._make_per_subject_segment(
                data=full_data,
                frame_labels=downsampled_labels,
                num_classes=num_classes,
                **extra,
            )

        except Exception as e:
            print(f"Error loading WESAD data: {e}")
            return []

    def _save_dataset_metadata(self, output_dir: Path):
        """Override to save additional subject-level metadata.csv."""
        # Call parent method to save standard metadata
        super()._save_dataset_metadata(output_dir)

        # Save subject-level metadata to CSV
        if self.subject_metadata_dict:
            import pandas as pd
            subject_df = pd.DataFrame.from_dict(self.subject_metadata_dict, orient='index')
            subject_df.index.name = 'subject_id'
            subject_df.reset_index(inplace=True)

            metadata_csv_path = output_dir / "subject_metadata.csv"
            subject_df.to_csv(metadata_csv_path, index=False)
            print(f"✓ Saved subject-level metadata to {metadata_csv_path}")
            print(f"  Columns: {list(subject_df.columns)}")
            print(f"  Subjects: {len(subject_df)}")

