import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
_CODE_DIR = '/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/code'
if _CODE_DIR not in sys.path:
    sys.path.append(_CODE_DIR)
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class PAMAP2DataLoader(UnifiedMemmapDataLoader):
    # PAMAP2 acc channels are in m/s^2; gyro is in rad/s and stays as-is.
    # First three channels are always acc (per the sensor_cols ordering below).
    source_unit = "m/s^2"
    n_acc_channels = 3

    def __init__(self, data_path, include_optional_activities=False, sensor_position=None):
        """
        Args:
            data_path: Path to raw PAMAP2 data directory.
            include_optional_activities: If True, include all 19 activity classes
                (protocol + optional). If False (default), use the standard 10-class
                subset recommended by the PAMAP2 paper for benchmarking.
            sensor_position: Optional position filter ('wrist', 'chest', 'ankle').
                If set, only the 3 accelerometer channels for that position are kept.

        Segmentation: one row per subject containing the full activity-filtered
        recording, with per-frame labels in annotation_data. The dataloader then
        chooses input_size at training time. Activity transitions inside a
        subject's recording become signal discontinuities (rows from different
        activities are concatenated by index after filtering).
        """
        self.sensor_position = sensor_position
        # Store original activity mapping for reference
        self._original_activity_labels = {
            0: 'transient',
            1: 'lying',
            2: 'sitting',
            3: 'standing',
            4: 'walking',
            5: 'running',
            6: 'cycling',
            7: 'nordic_walking',
            9: 'watching_tv',
            10: 'computer_work',
            11: 'car_driving',
            12: 'ascending_stairs',
            13: 'descending_stairs',
            16: 'vacuum_cleaning',
            17: 'ironing',
            18: 'folding_laundry',
            19: 'house_cleaning',
            20: 'playing_soccer',
            24: 'rope_jumping'
        }

        self.include_optional_activities = include_optional_activities

        if include_optional_activities:
            # All 19 activities: protocol + optional → remap to 0-18
            self.valid_original_ids = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 24]
        else:
            # Standard 10-class subset for benchmarking → remap to 0-9
            self.valid_original_ids = [0, 1, 2, 3, 4, 5, 6, 12, 13, 17]

        self.original_to_remapped = {orig_id: idx for idx, orig_id in enumerate(self.valid_original_ids)}
        self.remapped_to_original = {idx: orig_id for orig_id, idx in self.original_to_remapped.items()}
        
        # Now call parent init after setting up remapping
        super().__init__(data_path, "pamap2")
        
        # Subject information from the documents
        self.subject_info = {
            101: {'sex': 'Male', 'age': 27, 'height': 182, 'weight': 83, 'resting_hr': 75, 'max_hr': 193, 'dominant_hand': 'right'},
            102: {'sex': 'Female', 'age': 25, 'height': 169, 'weight': 78, 'resting_hr': 74, 'max_hr': 195, 'dominant_hand': 'right'},
            103: {'sex': 'Male', 'age': 31, 'height': 187, 'weight': 92, 'resting_hr': 68, 'max_hr': 189, 'dominant_hand': 'right'},
            104: {'sex': 'Male', 'age': 24, 'height': 194, 'weight': 95, 'resting_hr': 58, 'max_hr': 196, 'dominant_hand': 'right'},
            105: {'sex': 'Male', 'age': 26, 'height': 180, 'weight': 73, 'resting_hr': 70, 'max_hr': 194, 'dominant_hand': 'right'},
            106: {'sex': 'Male', 'age': 26, 'height': 183, 'weight': 69, 'resting_hr': 60, 'max_hr': 194, 'dominant_hand': 'right'},
            107: {'sex': 'Male', 'age': 23, 'height': 173, 'weight': 86, 'resting_hr': 60, 'max_hr': 197, 'dominant_hand': 'right'},
            108: {'sex': 'Male', 'age': 32, 'height': 179, 'weight': 87, 'resting_hr': 66, 'max_hr': 188, 'dominant_hand': 'left'},
            109: {'sex': 'Male', 'age': 31, 'height': 168, 'weight': 65, 'resting_hr': 54, 'max_hr': 189, 'dominant_hand': 'right'}
        }
        
        # Activity MET values from the protocol
        self.activity_met_values = {
            1: 1.0, 2: 1.8, 3: 1.8, 4: 3.5, 5: 7.5, 6: 4.0, 7: 5.5, 9: 1.0, 10: 1.5,
            11: 2.0, 12: 8.0, 13: 3.0, 16: 3.5, 17: 2.3, 18: 2.0, 19: 3.0, 20: 7.0, 24: 9.0, 0: 0.0
        }
    
    def _get_activity_labels(self):
        """Return remapped activity labels with consecutive indices"""
        remapped_labels = {}
        for remapped_idx, original_id in self.remapped_to_original.items():
            remapped_labels[remapped_idx] = self._original_activity_labels[original_id]
        return remapped_labels
    
    def _get_sampling_frequency(self) -> float:
        """PAMAP2 uses 100Hz sampling rate."""
        return 100.0
    
    def _get_pamap2_joint_mapping(self, dominant_hand):
        """
        Get joint mapping for PAMAP2 dataset based on dominant hand.
        The smartwatch is worn on the non-dominant hand.
        
        Args:
            dominant_hand (str): 'left', 'right'
            
        Returns:
            dict: Joint mapping with correct hand joint for non-dominant hand
        """
        # Determine non-dominant hand joint
        if dominant_hand == 'left':
            # If dominant hand is left, non-dominant (smartwatch) is on right hand
            hand_joint = 21  # Right hand joint
        elif dominant_hand == 'right':
            # If dominant hand is right, non-dominant (smartwatch) is on left hand  
            hand_joint = 17  # Left hand joint
        else:
            # Default to right hand if unknown
            hand_joint = 21
            
        return {
            'wrist': [hand_joint],  # Joint 17 (left wrist) for left-handed, 21 (right) for right-handed
            'chest': [11],         # Joint 11 (chest/torso)
            'ankle': [7]           # Joint 7 (right ankle/foot)
        }
    
    def _generate_imu_column_names(self):
        """Generate the complete 54-column structure as per PAMAP2 format"""
        columns = ['timestamp', 'activity_id', 'heart_rate']
        
        # For each IMU location (hand, chest, ankle)
        for location in ['wrist', 'chest', 'ankle']:
            # Temperature (1 column)
            columns.append(f'{location}_temperature')
            
            # 3D acceleration data ±16g (3 columns)
            for axis in ['x', 'y', 'z']:
                columns.append(f'{location}_3D_acceleration_16_{axis}')
            
            # 3D acceleration data ±6g (3 columns) 
            for axis in ['x', 'y', 'z']:
                columns.append(f'{location}_3D_acceleration_6_{axis}')
            
            # 3D gyroscope data (3 columns)
            for axis in ['x', 'y', 'z']:
                columns.append(f'{location}_3D_gyroscope_{axis}')
            
            # 3D magnetometer data (3 columns)
            for axis in ['x', 'y', 'z']:
                columns.append(f'{location}_3D_magnetometer_{axis}')
            
            # 4D orientation (4 columns - invalid in this dataset but present)
            for i in ['x', 'y', 'z', 'w']:
                columns.append(f'{location}_4D_orientation_{i}')
        
        return columns
    
    def _find_subject_paths(self, subjects):
        """Find subject data files.

        Searches data_path directly, then Protocol/ and Optional/ subdirectories.
        When include_optional_activities=True, also returns Optional/ paths so the
        base class processes both files per subject (segments are simply appended).
        """
        if subjects is None:
            subjects = list(range(101, 110))  # subjects 101-109

        # Build list of directories to search
        search_dirs = [self.data_path, self.data_path / 'Protocol']
        if self.include_optional_activities:
            search_dirs.append(self.data_path / 'Optional')

        name_patterns = [
            lambda sid: f"subject{sid}.dat",
            lambda sid: f"subject{sid:03d}.dat",
            lambda sid: f"subject10{sid}.dat",
        ]

        paths = []
        for subject_id in subjects:
            found_any = False
            for search_dir in search_dirs:
                if not search_dir.exists():
                    continue
                for pat_fn in name_patterns:
                    path = search_dir / pat_fn(subject_id)
                    if path.exists():
                        label = search_dir.name  # e.g. 'Protocol' or 'Optional'
                        print(f"Found subject {subject_id} ({label}): {path}")
                        paths.append((path, str(subject_id)))
                        found_any = True
                        break  # found in this dir, try next dir

            if not found_any:
                print(f"Warning: Could not find data file for subject {subject_id}")
                dat_files = list(self.data_path.glob("**/*.dat"))
                if dat_files:
                    print(f"Available .dat files: {[f.name for f in dat_files[:5]]}...")

        return paths
    
    def _load_subject_data(self, subject_path, subject_id):
        """Load and process data for a single subject"""
        
        # Generate proper column names (54 total)
        column_names = self._generate_imu_column_names()
        
        # Load data with proper whitespace separation
        df = pd.read_csv(subject_path, sep=' ', header=None, names=column_names, na_values='NaN')
        
        # Debug: Check what activities are actually in the file
        print(f"Subject {subject_id} raw activities: {df['activity_id'].value_counts().sort_index().to_dict()}")
        
        # Convert timestamp if needed
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        
        # Keep only valid activity IDs (standard 10 or full 19 depending on config)
        df_clean = df[df['activity_id'].isin(self.valid_original_ids)].copy()
        
        print(f"Subject {subject_id} after filtering: {df_clean['activity_id'].value_counts().sort_index().to_dict()}")
        
        # Apply the remapping to consecutive indices
        df_clean['original_activity_id'] = df_clean['activity_id'].copy()  # Keep original for reference
        df_clean['activity_id'] = df_clean['original_activity_id'].map(self.original_to_remapped)
        
        print(f"Subject {subject_id} remapped activities: {df_clean['activity_id'].value_counts().sort_index().to_dict()}")
        
        if len(df_clean) == 0:
            return []
        
        # Use recommended sensor columns (accelerometer ±16g for best quality)
        if self.sensor_position in ('wrist', 'chest', 'ankle'):
            # Position-specific: 3 accelerometer channels only (matches existing pamap2_<pos>)
            pos = self.sensor_position
            sensor_cols = [
                f'{pos}_3D_acceleration_16_x',
                f'{pos}_3D_acceleration_16_y',
                f'{pos}_3D_acceleration_16_z',
            ]
        else:
            sensor_cols = [
                # Wrist IMU - accelerometer 16g and gyroscope
                'wrist_3D_acceleration_16_x', 'wrist_3D_acceleration_16_y', 'wrist_3D_acceleration_16_z',
                'wrist_3D_gyroscope_x', 'wrist_3D_gyroscope_y', 'wrist_3D_gyroscope_z',

                # Chest IMU - accelerometer 16g and gyroscope
                'chest_3D_acceleration_16_x', 'chest_3D_acceleration_16_y', 'chest_3D_acceleration_16_z',
                'chest_3D_gyroscope_x', 'chest_3D_gyroscope_y', 'chest_3D_gyroscope_z',

                # Ankle IMU - accelerometer 16g and gyroscope
                'ankle_3D_acceleration_16_x', 'ankle_3D_acceleration_16_y', 'ankle_3D_acceleration_16_z',
                'ankle_3D_gyroscope_x', 'ankle_3D_gyroscope_y', 'ankle_3D_gyroscope_z'
            ]
        
        # Filter to only existing columns and handle NaN values
        sensor_cols = [col for col in sensor_cols if col in df_clean.columns]
        df_clean[sensor_cols] = df_clean[sensor_cols].fillna(0.0)  # Replace NaN with 0

        # --------------------------------------------------------------------
        # One row per subject: the entire activity-filtered recording with
        # per-frame labels in annotation_data. The dataloader picks input_size
        # at training time (annotation mode), so we no longer window here.
        # --------------------------------------------------------------------
        frame_activities = df_clean['activity_id'].values.astype(np.int32)
        unique_activities, counts = np.unique(frame_activities, return_counts=True)

        # Subjects whose activity filter leaves only one class (e.g. PAMAP2
        # subject 109 after dropping the optional activities) are useless for
        # HAR -- skip them.
        if len(unique_activities) < 2:
            only = (self._original_activity_labels.get(
                        self.remapped_to_original.get(int(unique_activities[0]), -1),
                        f"class {int(unique_activities[0])}")
                    if len(unique_activities) == 1 else "no valid activities")
            print(f"  Skipping subject {subject_id}: only one class present ({only})")
            return []

        subject_id_int = int(subject_id)
        subject_metadata = self.subject_info.get(subject_id_int, {})
        dominant_hand = subject_metadata.get('dominant_hand', 'right')

        # Original (un-remapped) id of the majority activity, for metadata only.
        majority_activity = int(unique_activities[np.argmax(counts)])
        majority_orig = int(df_clean.loc[df_clean['activity_id'] == majority_activity,
                                         'original_activity_id'].iloc[0])

        height = subject_metadata.get('height', 0)
        weight = subject_metadata.get('weight', 0)
        bmi = round(weight / ((height / 100) ** 2), 1) if height > 0 else 0

        return self._make_per_subject_segment(
            data=df_clean[sensor_cols].values.astype(np.float32),
            frame_labels=frame_activities,
            num_classes=len(self.valid_original_ids),
            majority_activity_name=self._original_activity_labels.get(majority_orig, 'unknown'),
            majority_activity_met=self.activity_met_values.get(majority_orig, 0.0),
            original_activity_id=majority_orig,
            sensor_types='accelerometer,gyroscope',
            sensor_locations=self.sensor_position or 'wrist,chest,ankle',
            unimts_joint_mapping=self._get_pamap2_joint_mapping(dominant_hand),
            detailed_channel_mapping=self._generate_detailed_channel_mapping(
                self._create_sensor_config(
                    'accelerometer,gyroscope',
                    self.sensor_position or 'wrist,chest,ankle',
                    self._get_pamap2_joint_mapping(dominant_hand),
                ),
                len(sensor_cols),
            ),
            subject_sex=subject_metadata.get('sex', 'unknown'),
            subject_age=subject_metadata.get('age', 0),
            subject_height=height,
            subject_weight=weight,
            subject_resting_hr=subject_metadata.get('resting_hr', 0),
            subject_max_hr=subject_metadata.get('max_hr', 0),
            subject_dominant_hand=dominant_hand,
            subject_bmi=bmi,
        )



