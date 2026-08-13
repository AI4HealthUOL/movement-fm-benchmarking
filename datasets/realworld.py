import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class RealworldDataLoader(UnifiedMemmapDataLoader):
    """
    Realworld2016 Activity Recognition Dataset
    Paper: https://sensor.informatik.uni-mannheim.de/#dataset_realworld
    Data Source: https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/

    15 subjects, ~50Hz sampling rate
    7 body positions: chest, forearm, head, shin, thigh, upperarm, waist
    Multiple sensors: accelerometer, gyroscope, magnetometer, light, sound
    8 activities: climbing_down/up, jumping, lying, running, sitting, standing, walking
    """
    # Android phone sensors return m/s^2.
    source_unit = "m/s^2"
    n_acc_channels = 3

    def __init__(self, data_path):
        super().__init__(data_path, "realworld2016")

        # Load demographics from CSV
        demographics_file = self.data_path / "realworld2016_demographics.csv"
        if demographics_file.exists():
            demo_df = pd.read_csv(demographics_file, sep=';')
            # Remove rows with NaN Subject values (empty rows)
            demo_df = demo_df.dropna(subset=['Subject'])
            self.subject_info = {}
            for _, row in demo_df.iterrows():
                subject_id = f"proband{int(row['Subject'])}"
                # Clean height/weight strings
                height_str = str(row['Height']).replace('cm', '').replace(' ', '').strip()
                weight_str = str(row['Weight']).replace('kg', '').replace(' ', '').strip()
                self.subject_info[subject_id] = {
                    'gender': row['Gender'],
                    'age': int(row['Age']),
                    'height': float(height_str) if height_str and height_str != 'nan' else None,
                    'weight': float(weight_str) if weight_str and weight_str != 'nan' else None,
                    'occupation': row['Occupation']
                }
        else:
            self.subject_info = {}

    def _get_activity_labels(self):
        return {
            0: 'climbing_down', 1: 'climbing_up', 2: 'jumping', 3: 'lying',
            4: 'running', 5: 'sitting', 6: 'standing', 7: 'walking'
        }

    def _get_sampling_frequency(self) -> float:
        """Realworld2016 uses ~50Hz sampling rate."""
        return 50.0

    def _find_subject_paths(self, subjects):
        """Find all subject directories."""
        subject_dirs = sorted(list(self.data_path.glob("proband*")))
        if subjects:
            # Exact match on directory name
            subject_dirs = [d for d in subject_dirs if d.name in subjects]
        return [(d, d.name) for d in subject_dirs if d.is_dir()]

    def _load_subject_data(self, subject_path, subject_id):
        """Emit one per-subject segment: all of the subject's activities
        concatenated (7 sensor positions -> 21 channels), with the per-activity
        label as the per-frame annotation.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here. Concatenating activities introduces signal
        discontinuities at the activity boundaries.
        """
        import zipfile

        data_dir = subject_path / "data"
        if not data_dir.exists():
            print(f"  Warning: data directory not found for {subject_id}")
            return []

        # Activity mapping from file names
        activity_map = {
            'climbingdown': 0, 'climbingup': 1, 'jumping': 2, 'lying': 3,
            'running': 4, 'sitting': 5, 'standing': 6, 'walking': 7,
        }
        positions = ['chest', 'forearm', 'head', 'shin', 'thigh', 'upperarm', 'waist']

        data_parts, label_parts = [], []
        for activity_name, activity_label in activity_map.items():
            acc_file = data_dir / f"acc_{activity_name}_csv.zip"
            if not acc_file.exists():
                print(f"  Skipping {activity_name} for {subject_id}: file not found")
                continue
            try:
                position_data = {}
                with zipfile.ZipFile(acc_file, 'r') as z:
                    for pos in positions:
                        csv_name = f"acc_{activity_name}_{pos}.csv"
                        if csv_name in z.namelist():
                            with z.open(csv_name) as f:
                                # Skip first row (header) and use explicit column names.
                                df_pos = pd.read_csv(f, skiprows=1, header=None, names=['time', 'x', 'y', 'z'])
                                position_data[pos] = df_pos[['x', 'y', 'z']].values

                # Only process if we have data from all 7 positions.
                if len(position_data) != 7:
                    print(f"  Skipping {activity_name} for {subject_id}: only {len(position_data)}/7 positions found")
                    continue

                # Truncate all positions to the same length and concatenate channels.
                min_length = min(len(position_data[pos]) for pos in positions)
                full_data = np.concatenate(
                    [position_data[pos][:min_length] for pos in positions], axis=1
                ).astype(np.float32)
            except Exception as e:
                print(f"  ✗ Error loading {activity_name} for {subject_id}: {e}")
                continue

            if len(full_data) == 0:
                continue
            data_parts.append(full_data)
            label_parts.append(np.full(len(full_data), int(activity_label), dtype=np.int32))
            print(f"  ✓ Loaded {activity_name} for {subject_id}: {len(full_data)} samples")

        if not data_parts:
            print(f"  no usable activities for subject {subject_id}; skipping")
            return []

        data = np.concatenate(data_parts, axis=0)
        frame_labels = np.concatenate(label_parts, axis=0)

        subject_demo = self.subject_info.get(subject_id, {})
        return self._make_per_subject_segment(
            data=data,
            frame_labels=frame_labels,
            num_classes=len(self.activity_labels),
            sensor_types='accelerometer',
            sensor_locations=','.join(positions),
            unimts_joint_mapping={
                'chest': [9],          # Spine (upper spine/chest area)
                'forearm': [18, 19],   # Left and right elbows
                'head': [15],          # Head (top of body)
                'shin': [7, 8],        # Left and right ankles
                'thigh': [1, 2],       # Left and right hips
                'upperarm': [16, 17],  # Left and right shoulders
                'waist': [0],          # Pelvis
            },
            subject_age=subject_demo.get('age'),
            subject_gender=subject_demo.get('gender'),
            subject_height=subject_demo.get('height'),
            subject_weight=subject_demo.get('weight'),
            subject_occupation=subject_demo.get('occupation'),
        )


