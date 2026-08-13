import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import sys
sys.path.append('/fs/dss/home/zert4934/fm_movement/fm-benchmarking/code')
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold
from .base import UnifiedMemmapDataLoader

class KFallDataLoader(UnifiedMemmapDataLoader):
    '''https://www.kaggle.com/datasets/usmanabbasi2002/kfall-dataset/data'''
    # KFall IMU is already in g (per inspection: ||mean|| ~ 1.0).
    source_unit = "g"
    n_acc_channels = 3

    def __init__(self, data_path, binary_classification=False):
        self.binary_classification = binary_classification
        super().__init__(data_path, "kfall")
        self.sensor_data_path = self.data_path / "sensor_data_new"
        self.labels_path = self.data_path / "label_data_new"
        self._load_labels()
    
    def _get_activity_labels(self):
        if self.binary_classification:
            # Binary fall detection: 0=non-fall, 1=fall
            return {0: 'non_fall', 1: 'fall'}
        else:
            # Full 36-class task classification mapped to consecutive indices 0-35
            task_names = {
                'T01': 'stand_30s', 'T02': 'stand_bend_back', 'T03': 'pick_up_object',
                'T04': 'gently_jump', 'T05': 'stand_sit_ground_getup', 'T06': 'walk_normal_4m',
                'T07': 'walk_quickly_4m', 'T08': 'jog_normal_4m', 'T09': 'jog_quickly_4m',
                'T10': 'stumble_while_walking', 'T11': 'sit_chair_30s', 'T12': 'sit_sofa_30s',
                'T13': 'sit_chair_normal', 'T14': 'sit_chair_quickly', 'T15': 'collapse_into_chair',
                'T16': 'stand_sit_sofa_getup', 'T17': 'lie_bed_30s', 'T18': 'lie_bed_normal',
                'T19': 'lie_bed_quickly', 'T20': 'forward_fall_sit_down', 'T21': 'backward_fall_sit_down', 
                'T22': 'lateral_fall_sit_down', 'T23': 'forward_fall_get_up', 'T24': 'lateral_fall_get_up', 
                'T25': 'forward_fall_sitting_fainting', 'T26': 'lateral_fall_sitting_fainting', 
                'T27': 'backward_fall_sitting_fainting', 'T28': 'vertical_fall_walking_fainting', 
                'T29': 'fall_walking_hands_dampen', 'T30': 'forward_fall_walking_trip', 
                'T31': 'forward_fall_jogging_trip', 'T32': 'forward_fall_walking_slip', 
                'T33': 'lateral_fall_walking_slip', 'T34': 'backward_fall_walking_slip',
                'T35': 'walk_stairs_normal', 'T36': 'walk_stairs_quickly'
            }
            # Map to consecutive indices 0-35
            task_codes = ['T01', 'T02', 'T03', 'T04', 'T05', 'T06', 'T07', 'T08', 'T09', 'T10',
                         'T11', 'T12', 'T13', 'T14', 'T15', 'T16', 'T17', 'T18', 'T19', 'T20',
                         'T21', 'T22', 'T23', 'T24', 'T25', 'T26', 'T27', 'T28', 'T29', 'T30',
                         'T31', 'T32', 'T33', 'T34', 'T35', 'T36']
            return {i: task_names[task_code] for i, task_code in enumerate(task_codes)}
    
    def _get_sampling_frequency(self) -> float:
        """KFall uses 100Hz sampling rate."""
        return 100.0
    
    def _get_task_name(self, task_code):
        """Get human-readable task name from task code."""
        task_names = {
            'T01': 'stand_30s', 'T02': 'stand_bend_back', 'T03': 'pick_up_object',
            'T04': 'gently_jump', 'T05': 'stand_sit_ground_getup', 'T06': 'walk_normal_4m',
            'T07': 'walk_quickly_4m', 'T08': 'jog_normal_4m', 'T09': 'jog_quickly_4m',
            'T10': 'stumble_while_walking', 'T11': 'sit_chair_30s', 'T12': 'sit_sofa_30s',
            'T13': 'sit_chair_normal', 'T14': 'sit_chair_quickly', 'T15': 'collapse_into_chair',
            'T16': 'stand_sit_sofa_getup', 'T17': 'lie_bed_30s', 'T18': 'lie_bed_normal',
            'T19': 'lie_bed_quickly', 'T20': 'forward_fall_sit_down', 'T21': 'backward_fall_sit_down', 
            'T22': 'lateral_fall_sit_down', 'T23': 'forward_fall_get_up', 'T24': 'lateral_fall_get_up', 
            'T25': 'forward_fall_sitting_fainting', 'T26': 'lateral_fall_sitting_fainting', 
            'T27': 'backward_fall_sitting_fainting', 'T28': 'vertical_fall_walking_fainting', 
            'T29': 'fall_walking_hands_dampen', 'T30': 'forward_fall_walking_trip', 
            'T31': 'forward_fall_jogging_trip', 'T32': 'forward_fall_walking_slip', 
            'T33': 'lateral_fall_walking_slip', 'T34': 'backward_fall_walking_slip',
            'T35': 'walk_stairs_normal', 'T36': 'walk_stairs_quickly'
        }
        return task_names.get(task_code, 'unknown')
    
    def _load_labels(self):
        try:
            label_files = list(self.labels_path.glob("SA*_label.xlsx")) 
            all_labels = []
            for file in label_files:
                df_label = pd.read_excel(file)
                df_label['Participant_ID'] = file.stem.split('_')[0]
                
                # Handle multi-index structure
                df_label['Task Code (Task ID)'] = df_label['Task Code (Task ID)'].ffill()
                df_label['Description'] = df_label['Description'].ffill()
                df_label = df_label.dropna(subset=['Trial ID'])
                
                all_labels.append(df_label)
            self.labels_df = pd.concat(all_labels, ignore_index=True) if all_labels else pd.DataFrame()
            
        except Exception as e:
            print(f"Error loading labels: {e}")
            self.labels_df = pd.DataFrame()
    
    def _find_subject_paths(self, subjects):
        subject_dirs = [d for d in self.sensor_data_path.iterdir() 
                       if d.is_dir() and d.name.startswith('SA')]
        if subjects:
            subject_dirs = [d for d in subject_dirs if d.name in subjects]
        return [(d, d.name) for d in subject_dirs]
    
    def _load_subject_data(self, subject_path, subject_id):
        """Emit one per-subject segment: all of the subject's trials concatenated,
        with per-frame labels in annotation_data.

        Binary mode: per-frame label is 1 only inside the annotated fall window
            (onset..impact) of a fall trial, 0 everywhere else.
        Multi-class mode: per-frame label is the trial's task index (0-35),
            constant within a trial.

        The dataloader picks input_size at training time (annotation mode), so we
        no longer window here. Concatenating trials introduces signal
        discontinuities at the trial boundaries.
        """
        subject_num = subject_id[2:]  # SA06 -> 06
        csv_files = sorted(subject_path.glob(f"S{subject_num}*.csv"))

        # T01->0 ... T36->35
        task_code_to_idx = {f'T{i:02d}': i - 1 for i in range(1, 37)}
        min_trial_length = 100  # Minimum 1 second at 100Hz

        data_parts, label_parts = [], []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
            except Exception as e:
                print(f"  Error loading {csv_file.name}: {e}")
                continue

            # Keep only the 3 acc axes; the gyro is dropped (FM benchmark
            # pipeline consumes 3 acc channels per body position).
            if 'AccX' in df.columns:
                sensor_cols = ['AccX', 'AccY', 'AccZ']
            else:
                print(f"  Skipping {csv_file.name} - missing acc columns")
                continue

            # Parse task and trial from filename, e.g. "S06T20R01" -> S06 / T20 / R01.
            filename = csv_file.stem
            if len(filename) < 9:
                print(f"  Skipping {csv_file.name} - filename too short")
                continue
            file_subject_id = filename[:3]
            task_part = filename[3:6]
            trial_part = filename[6:9]
            task_num = int(task_part[1:])
            is_fall_activity = 20 <= task_num <= 34

            trial_data = df[sensor_cols].values.astype(np.float32)
            if len(trial_data) < min_trial_length:
                print(f"  Skipping {csv_file.name} - too short ({len(trial_data)} < {min_trial_length})")
                continue
            n_frames = len(trial_data)

            if self.binary_classification:
                # Per-frame fall mask: 1 only inside the annotated onset..impact window.
                frame_labels = np.zeros(n_frames, dtype=np.int32)
                if is_fall_activity and len(self.labels_df) > 0:
                    label_subject_id = f"SA{file_subject_id[1:]}"
                    trial_num = int(trial_part[1:])
                    fall_task_code = f"F{task_num-19:02d} ({task_num})"
                    fall_info = self.labels_df[
                        (self.labels_df['Task Code (Task ID)'] == fall_task_code) &
                        (self.labels_df['Trial ID'] == trial_num) &
                        (self.labels_df['Participant_ID'] == label_subject_id)
                    ]
                    if len(fall_info) > 0:
                        fall_onset = int(fall_info.iloc[0]['Fall_onset_frame'])
                        fall_impact = int(fall_info.iloc[0]['Fall_impact_frame'])
                        frame_labels[fall_onset:fall_impact + 1] = 1
            else:
                # Per-frame task index (constant within a trial).
                task_idx = task_code_to_idx.get(task_part, 0)
                frame_labels = np.full(n_frames, int(task_idx), dtype=np.int32)

            data_parts.append(trial_data)
            label_parts.append(frame_labels)

        if not data_parts:
            print(f"  no usable trials for subject {subject_id}; skipping")
            return []

        data = np.concatenate(data_parts, axis=0)
        frame_labels = np.concatenate(label_parts, axis=0)
        num_classes = 2 if self.binary_classification else len(self._get_activity_labels())

        return self._make_per_subject_segment(
            data=data,
            frame_labels=frame_labels,
            num_classes=num_classes,
            sensor_types='accelerometer',
            sensor_locations='waist',
            unimts_joint_mapping={'waist': [0, 11]},  # Waist to lower back (0) and chest (11)
        )


