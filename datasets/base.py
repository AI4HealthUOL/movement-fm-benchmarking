import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
from abc import ABC, abstractmethod
import sys
_CODE_DIR = '/dss/work/zert4934/FM_EXPERIMENTS/fm-benchmarking/code'
if _CODE_DIR not in sys.path:
    sys.path.append(_CODE_DIR)
from clinical_ts.data.time_series_dataset import TimeSeriesDataset, TimeSeriesDatasetConfig
from sklearn.model_selection import StratifiedKFold

class UnifiedMemmapDataLoader(ABC):
    """Creates single memmap file per dataset with all subjects combined."""
    
    def __init__(self, data_path: Union[str, Path], dataset_name: str):
        self.data_path = Path(data_path)
        self.dataset_name = dataset_name
        self.df = None
        self.activity_labels = self._get_activity_labels()
        self.label_to_idx = {label: idx for idx, label in enumerate(self.activity_labels.keys())}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
    
    def _create_soft_labels(self, frame_labels, num_classes=None):
        """Create soft labels from frame-level annotations.
        
        Args:
            frame_labels: Array of frame-level labels
            num_classes: Number of classes (if None, uses self.activity_labels)
            
        Returns:
            numpy array of soft labels (proportions)
        """
        if num_classes is None:
            num_classes = len(self.activity_labels)
        
        # Count occurrences of each label
        unique_labels, counts = np.unique(frame_labels, return_counts=True)
        total_frames = len(frame_labels)
        
        # Create soft label vector
        soft_labels = np.zeros(num_classes, dtype=np.float32)
        for label, count in zip(unique_labels, counts):
            label_int = int(label)  # Ensure label is an integer
            if 0 <= label_int < num_classes:
                soft_labels[label_int] = count / total_frames
        
        return soft_labels
    
    def _is_multi_label_segment(self, frame_labels):
        """Check if segment contains multiple significant activities.
        
        Args:
            frame_labels: Array of frame-level labels
            threshold: Minimum proportion for an activity to be considered significant
            
        Returns:
            bool: True if segment has multiple activities above threshold
        """
        unique_labels = np.unique(frame_labels)
        return len(unique_labels) > 1

    def _make_per_subject_segment(self, data, frame_labels, num_classes=None, **extra_metadata):
        """Build a single per-subject segment from a whole-recording array.

        This is the canonical way to produce annotation-mode segments: one row
        per subject holding the entire (filtered) recording, with per-frame
        integer labels in ``annotation_data``. At training time the dataloader
        crops an arbitrary input_size and SequenceToSampleLabelTransform derives
        the per-crop target from the frames the crop actually covers.

        Args:
            data: float array (T, C) -- the subject's entire recording.
            frame_labels: int array (T,) -- per-frame class index, same length
                as ``data``. Frames that should not exist in the output must be
                removed (and ``data`` sliced to match) before calling this.
            num_classes: number of classes (defaults to len(self.activity_labels)).
            **extra_metadata: dataset-specific fields merged into the segment
                dict (e.g. subject_id, sensor_types, sensor_locations,
                unimts_joint_mapping, detailed_channel_mapping, subject_age,
                source_unit, ...).

        Returns:
            A one-element list ``[segment_dict]`` so callers can
            ``return self._make_per_subject_segment(...)`` directly, or ``[]``
            if the recording is empty.
        """
        data = np.asarray(data, dtype=np.float32)
        frame_labels = np.asarray(frame_labels).astype(np.int32)

        if data.ndim == 1:
            data = data[:, None]
        if len(data) == 0 or len(frame_labels) == 0:
            print("  Skipping subject: empty recording after filtering")
            return []
        if len(data) != len(frame_labels):
            raise ValueError(
                f"per-subject segment: data has {len(data)} frames but "
                f"frame_labels has {len(frame_labels)}"
            )

        if num_classes is None:
            num_classes = len(self.activity_labels)

        unique, counts = np.unique(frame_labels, return_counts=True)
        soft = self._create_soft_labels(frame_labels, num_classes=num_classes).astype(np.float32)
        majority = int(unique[np.argmax(counts)])

        # Sampling frequency for the (informational) duration field.
        fs = self._get_sampling_frequency()
        if isinstance(fs, dict):
            fs = fs.get("primary", next(iter(fs.values())))

        segment = {
            "data": data,
            "annotation_data": frame_labels,
            "label": soft,                       # fractional vector (soft label)
            "hard_label": majority,              # majority class index
            "soft_labels": soft,
            "is_multi_label": len(unique) > 1,
            "contains_transition": len(unique) > 1,
            "activity_counts": {int(a): int(c) for a, c in zip(unique, counts)},
            "window_duration_seconds": len(data) / float(fs) if fs else 0.0,
            "n_channels": data.shape[1],
        }
        # Dataset-specific metadata (subject_id, sensor layout, demographics, ...).
        segment.update(extra_metadata)
        return [segment]

    def _generate_detailed_channel_mapping(self, sensor_config, n_channels):
        """
        Generate detailed channel-to-location mapping for any dataset.
        
        Args:
            sensor_config (dict): Configuration with sensor types, locations, and layout
            n_channels (int): Total number of channels in the data
            
        Returns:
            dict: Mapping from channel_name to channel_index
                 Format: 'location_modality_axis' -> channel_idx (e.g., 'wrist_acc_x' -> 0)
        """
        channel_mapping = {}
        channel_idx = 0
        
        # Iterate through sensors and their locations
        for sensor_info in sensor_config.get('sensors', []):
            modality = sensor_info['modality']  # e.g., 'acc', 'gyro', 'eda'
            location = sensor_info['location']   # e.g., 'back', 'wrist', 'chest'
            joint_ids = sensor_info['joint_ids'] # e.g., [0, 5] or [17]
            axes = sensor_info.get('axes', ['0']) # e.g., ['x', 'y', 'z'] or ['0'] for single channel
            
            # For each axis of this sensor
            for axis in axes:
                if channel_idx >= n_channels:
                    break
                    
                # For datasets with multiple sensors at same location, use first joint
                # For single sensor per location, this will be the appropriate joint
                primary_joint = joint_ids[0] if joint_ids else 0
                
                channel_name = f"{location}_{modality}_{axis}"
                channel_mapping[channel_name] = channel_idx
                channel_idx += 1
        
        return channel_mapping
    
    def _create_sensor_config(self, sensor_types, sensor_locations, joint_mapping, channel_layout=None):
        """
        Create standardized sensor configuration from dataset metadata.
        
        Args:
            sensor_types (str): Comma-separated sensor types (e.g., 'accelerometer,gyroscope')
            sensor_locations (str): Comma-separated locations (e.g., 'back,thigh')  
            joint_mapping (dict): Location to joint mapping (e.g., {'back': [0, 5]})
            channel_layout (dict): Optional custom channel layout per sensor
            
        Returns:
            dict: Standardized sensor configuration
        """
        # Parse sensor types and locations
        types_list = [t.strip() for t in sensor_types.split(',')]
        locations_list = [l.strip() for l in sensor_locations.split(',')]
        
        # Standard modality mappings
        modality_map = {
            'accelerometer': 'acc',
            'gyroscope': 'gyro', 
            'magnetometer': 'mag',
            'electrodermal_activity': 'eda',
            'temperature': 'temp',
            'blood_volume_pulse': 'bvp',
            'heart_rate': 'hr'
        }
        
        # Standard axes for different sensor types
        standard_axes = {
            'acc': ['x', 'y', 'z'],
            'gyro': ['x', 'y', 'z'],
            'mag': ['x', 'y', 'z'],
            'eda': ['0'],
            'temp': ['0'],
            'bvp': ['0'],
            'hr': ['0']
        }
        
        sensors = []
        
        # Create sensor entries for each location-modality combination
        for location in locations_list:
            joint_ids = joint_mapping.get(location, [0])  # Default to joint 0 if not found
            
            for sensor_type in types_list:
                modality = modality_map.get(sensor_type, sensor_type)
                axes = standard_axes.get(modality, ['0'])
                
                # Use custom layout if provided
                if channel_layout and f"{location}_{modality}" in channel_layout:
                    axes = channel_layout[f"{location}_{modality}"]['axes']
                
                sensors.append({
                    'modality': modality,
                    'location': location,
                    'joint_ids': joint_ids,
                    'axes': axes,
                    'sensor_type': sensor_type
                })
        
        return {'sensors': sensors}
    
    @abstractmethod
    def _get_sampling_frequency(self) -> Union[float, Dict[str, float]]:
        """Return sampling frequency/frequencies for the dataset."""
        pass
    
    # Per-loader declaration of the unit the raw signal arrives in. Subclasses override
    # this (or set it in __init__) so the canonical on-disk unit is always g.
    # Recognized values: "g", "m/s^2", "adxl345_13bit_16g", "empatica_e4_int8".
    source_unit: str = "g"

    # Optional integer index of the first channel that is *not* acceleration (and so
    # should NOT be unit-converted). For datasets storing acc+gyro+..., set this to 3
    # to leave gyro/heart-rate/temperature alone. None means "convert all channels".
    n_acc_channels: Optional[int] = None

    # Whether to remove activity classes not performed by ALL subjects at prep
    # time. Default OFF: we keep ALL activities and instead rely on multi-label
    # stratification to spread classes across folds, plus a best-effort guarantee
    # that the val/test folds are class-complete (see _add_strat_fold_column).
    # Set True on a loader only if you explicitly want incomplete classes dropped.
    remove_incomplete_classes: bool = False

    _UNIT_TO_G = {
        "g":                    1.0,
        "milli_g":              1.0 / 1000.0,
        "m/s^2":                1.0 / 9.80665,
        "adxl345_13bit_16g":    1.0 / 256.0,
        "empatica_e4_int8":     1.0 / 64.0,
    }

    def create_unified_memmap(self,
                             subjects: Optional[List[str]] = None,
                             output_dir: Union[str, Path] = None,
                             min_segment_length: int = 1,
                             use_annotation: bool = False,
                             **kwargs) -> pd.DataFrame:
        """Create single memmap file containing all dataset segments."""
        
        if output_dir is None:
            output_dir = Path.cwd() / "processed" / self.dataset_name
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Collect all data first
        all_segments = []
        all_labels = []
        data_records = []
        
        subject_paths = self._find_subject_paths(subjects)
        
        for subject_path, subject_id in subject_paths:
            print(f"Processing subject {subject_id}")
            
            try:
                segments = self._load_subject_data(subject_path, subject_id)
                print(f"  Received {len(segments)} segments from _load_subject_data")

                segments_added = 0
                segments_skipped = 0
                for local_seg_idx, segment in enumerate(segments):
                    if len(segment['data']) < min_segment_length:
                        segments_skipped += 1
                        continue

                    # Store segment data, converting to canonical unit g if needed.
                    seg_unit = segment.get("source_unit", self.source_unit)
                    if seg_unit not in self._UNIT_TO_G:
                        raise ValueError(
                            f"Loader {self.dataset_name} declared source_unit={seg_unit!r}, "
                            f"which is not in {list(self._UNIT_TO_G)}"
                        )
                    scale = self._UNIT_TO_G[seg_unit]
                    arr = segment['data'].astype(np.float32)
                    if scale != 1.0:
                        n_acc = self.n_acc_channels if self.n_acc_channels is not None else arr.shape[1]
                        arr[:, :n_acc] = arr[:, :n_acc] * np.float32(scale)
                    all_segments.append(arr)
                    segments_added += 1
                    
                    # Handle annotation data. If the loader didn't emit a per-frame
                    # label array, synthesize a constant one from hard_label / label
                    # so the annotation=True flow works uniformly across loaders.
                    ann = segment.get('annotation_data')
                    if ann is None:
                        lab = segment.get('hard_label', segment.get('label'))
                        if isinstance(lab, (int, np.integer)):
                            ann = np.full(len(arr), int(lab), dtype=np.int32)
                        elif hasattr(lab, '__len__') and len(lab) > 1:
                            ann = np.full(len(arr), int(np.argmax(lab)), dtype=np.int32)
                    if ann is not None:
                        all_labels.append(np.asarray(ann, dtype=np.int32))
                    
                    # Create metadata record - copy segment structure directly
                    record = {
                        'data': f"seg_{len(data_records):06d}.npy",  # filename for reformat_as_memmap
                        'data_length': len(segment['data']),
                        'subject_id': subject_id,
                    }
                    
                    # Copy all segment metadata directly (label, hard_label, soft_labels, etc.)
                    for k, v in segment.items():
                        if k not in ['data', 'annotation_data']:  # Skip data arrays
                            record[k] = v
                    
                    # Add sampling frequency
                    sampling_freq = self._get_sampling_frequency()
                    if isinstance(sampling_freq, dict):
                        record['sampling_frequencies'] = str(sampling_freq)
                        # Add primary frequency if available
                        if 'primary' in sampling_freq:
                            record['sampling_frequency'] = sampling_freq['primary']
                    else:
                        record['sampling_frequency'] = sampling_freq
                    
                    # Add annotation filename if we either had or just synthesized one
                    if ann is not None:
                        record['label_file'] = f"seg_{len(data_records):06d}_label.npy"
                    
                    # All segment metadata already copied above
                    
                    data_records.append(record)

                print(f"  Added {segments_added} segments, skipped {segments_skipped} (too short)")

            except Exception as e:
                print(f"  ✗ Error processing {subject_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\nTotal segments collected: {len(all_segments)}")
        print(f"Total data records: {len(data_records)}")

        if not all_segments:
            print("❌ No valid segments found!")
            return pd.DataFrame()

        # Class filtering BEFORE writing the memmap:
        #   - globally-absent classes (no positives anywhere) are ALWAYS dropped
        #     (dead label-space dimensions, e.g. har70plus class 1);
        #   - incomplete classes (in some but not all subjects) are dropped only
        #     if the loader sets remove_incomplete_classes=True (default False).
        if len(all_labels) == len(all_segments):
            all_labels, data_records = self._filter_classes(
                all_labels, data_records,
                drop_incomplete=getattr(self, "remove_incomplete_classes", False),
            )

        print(f"✓ Creating unified memmap with {len(all_segments)} total segments...")
        
        # Save segments as temporary npy files
        temp_dir = output_dir / "temp"
        temp_dir.mkdir(exist_ok=True)
        
        # Save all segments
        for i, (segment, record) in enumerate(zip(all_segments, data_records)):
            np.save(temp_dir / record['data'], segment)
            
            # Save annotation if present
            if i < len(all_labels) and 'label_file' in record:
                np.save(temp_dir / record['label_file'], all_labels[i])
        
        # Create dataframe for reformat_as_memmap
        temp_df = pd.DataFrame(data_records)
        
        # Use reformat_as_memmap to create proper memmap structure
        from clinical_ts.data.time_series_dataset_utils import reformat_as_memmap

        # Annotation mode: build a parallel memmap_label.npy from per-frame label arrays.
        # Requires that _load_subject_data emitted segment["annotation_data"] (an int
        # array of length data_length) and that base.py wrote it to seg_*_label.npy.
        annotation_mode = bool(use_annotation and all_labels)
        if annotation_mode and len(all_labels) != len(all_segments):
            print(f"WARNING: annotation_mode requested but only {len(all_labels)}/{len(all_segments)} "
                  f"segments have annotation_data; falling back to annotation_mode=False")
            annotation_mode = False

        self.df = reformat_as_memmap(
            df=temp_df,
            target_filename=output_dir / "memmap.npy",
            data_folder=temp_dir,
            annotation=annotation_mode,
            delete_npys=False,  # KEEP individual segment files for archival
            col_data="data",
            # In annotation mode the per-frame label .npy files were stored under "label_file"
            # (see segment writing loop above). Otherwise stick with the old behaviour.
            col_lbl="label_file" if annotation_mode else "label",
            batch_length=1000000
        )

        # Calculate statistics using dataset utils
        self._calculate_stats_with_utils(output_dir)

        # DO NOT clean up temp directory - keep segments for archival
        # import shutil
        # if temp_dir.exists():
        #     shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"Kept segment files in: {temp_dir}")
        
        # Save dataset metadata
        self._save_dataset_metadata(output_dir)

        # Declare the canonical unit so downstream code can verify.
        import json
        (output_dir / "unit.json").write_text(json.dumps({
            "unit": "g",
            "source_unit": self.source_unit,
            "scale_applied": self._UNIT_TO_G[self.source_unit],
            "n_acc_channels": self.n_acc_channels,
        }, indent=2))

        print(f"Created memmap dataset in {output_dir}")
        print(f"Files created: df_memmap.pkl, memmap.npy, memmap_meta.npz")
        if annotation_mode:
            print(f"Also created: memmap_label.npy, memmap_label_meta.npz "
                  f"(per-frame annotations, use annotation=True at training time)")
        
        return self.df
    
    def _calculate_stats_with_utils(self, output_dir: Path):
        """Calculate channel-wise statistics using dataset utils."""
        from clinical_ts.data.time_series_dataset_utils import dataset_get_stats
        
        # Load the memmap meta to get actual data
        meta = np.load(output_dir / "memmap_meta.npz", allow_pickle=True)
        first_shape = meta['shape'][0]
        
        memmap_file = np.memmap(
            output_dir / "memmap.npy",
            dtype=meta['dtype'].item(),
            mode='r',
            shape=tuple(first_shape)
        )
        
        # Calculate channel-wise statistics for each segment
        all_channel_means = []
        all_channel_stds = []
        all_lengths = []
        
        for idx, row in self.df.iterrows():
            data_idx = row['data']
            start = int(meta['start'][data_idx])
            length = int(meta['length'][data_idx])
            
            segment_data = memmap_file[start:start+length]  # Shape: (timesteps, channels)
            
            # Calculate channel-wise statistics (axis=0 means across timesteps)
            segment_mean = np.mean(segment_data, axis=0)  # Shape: (channels,)
            segment_std = np.std(segment_data, axis=0)    # Shape: (channels,)
            
            all_channel_means.append(segment_mean)
            all_channel_stds.append(segment_std)
            all_lengths.append(length)
            
            # Store scalar statistics for the dataframe (for compatibility)
            self.df.loc[idx, 'data_mean'] = np.mean(segment_data)  # Scalar
            self.df.loc[idx, 'data_std'] = np.std(segment_data)    # Scalar
            self.df.loc[idx, 'data_length'] = length
        
        # Calculate weighted channel-wise statistics across all segments
        all_channel_means = np.array(all_channel_means)  # Shape: (n_segments, n_channels)
        all_channel_stds = np.array(all_channel_stds)    # Shape: (n_segments, n_channels)
        all_lengths = np.array(all_lengths)              # Shape: (n_segments,)
        
        # Weight by segment length for proper aggregation
        total_length = np.sum(all_lengths)
        weights = all_lengths / total_length  # Shape: (n_segments,)
        
        # Calculate weighted mean per channel
        mean = np.sum(all_channel_means * weights[:, np.newaxis], axis=0)  # Shape: (n_channels,)
        
        # Calculate weighted std per channel (using the formula for combining variances)
        weighted_var = np.sum(weights[:, np.newaxis] * (all_channel_stds**2 + 
                                                        (all_channel_means - mean[np.newaxis, :])**2), axis=0)
        std = np.sqrt(weighted_var)  # Shape: (n_channels,)
        
        print(f"Calculated channel-wise statistics: mean shape {mean.shape}, std shape {std.shape}")
        
        # Save the channel-wise statistics
        np.save(output_dir / "mean.npy", mean.astype(np.float32))
        np.save(output_dir / "std.npy", std.astype(np.float32))
        
        del memmap_file
    
    def _save_dataset_metadata(self, output_dir: Path):
        """Save additional metadata using save_dataset."""
        from clinical_ts.data.time_series_dataset_utils import save_dataset
        
        # Add strat_fold column before saving
        self.df = self._add_strat_fold_column(self.df)

        # Add explicit split column (train/val/test) for clarity
        self.df = self._add_split_column(self.df)

        # Create label mappings
        lbl_itos = {idx: name for idx, name in enumerate(self.activity_labels.values())}

        # Load calculated statistics
        mean = np.load(output_dir / "mean.npy") if (output_dir / "mean.npy").exists() else None
        std = np.load(output_dir / "std.npy") if (output_dir / "std.npy").exists() else None

        # Save using the existing save_dataset utility with CORRECT filename
        save_dataset(self.df, lbl_itos, mean, std, output_dir, df_filename="df_memmap.pkl")

        # Save backup df.pkl
        self.df.to_pickle(output_dir / "df.pkl", protocol=4)

        # Save CSV for convenience
        self.df.to_csv(output_dir / f"{self.dataset_name}_metadata.csv", index=False)

        print(f"Dataset metadata saved to {output_dir}")
        print(f"Created files: df_memmap.pkl, lbl_itos.pkl, mean.npy, std.npy")
        print(f"Strat_fold distribution: {self.df['strat_fold'].value_counts().sort_index().to_dict()}")
        print(f"Split distribution: {self.df['split'].value_counts().to_dict()}")

    def _add_strat_fold_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add strat_fold column using Sechidis-2011 multi-label stratification.

        Scheme (matches the benchmark methods description):
          - MULTI-LABEL stratification on the prediction targets (the set of
            activity classes present per subject), respecting subject
            assignment (no subject appears in more than one fold).
          - NO cross-validation (the ranking/significance method does not fit
            CV). Every dataset gets ONE stratified, subject-grouped 8:1:1 split.
          - >= 10 subjects  -> 10 stratified folds, consumed as a single split
            (8 folds train / 1 val=fold 8 / 1 test=fold 9).
          - <  10 subjects  -> one 80/10/10 Sechidis split encoded as
            train->fold 0, val->fold 8, test->fold 9 (max strat_fold = 9 =>
            n_folds = 10 => is_cv = False => one run, no fold pooling).

        The per-fold train/val/test ASSIGNMENT happens at train time
        (lite.base.Main_Lite.setup, driven by --cv-fold); here we only carve
        the K subject-stratified folds.
        """
        # The Sechidis stratify helper is colocated with the datasets package.
        _STRAT_DIR = str(Path(__file__).resolve().parent)
        if _STRAT_DIR not in sys.path:
            sys.path.insert(0, _STRAT_DIR)
        from stratify import stratified_subsets
        import numpy as np

        df = df.copy()
        df['strat_fold'] = -1

        # --- Build the MULTI-LABEL stratification target ---------------------
        # "Prediction targets" = the multi-hot set of activity classes a subject
        # performs (present anywhere in their recording). Prefer the per-class
        # fraction vector (soft_labels) -> presence = fraction > 0. Fall back to
        # a single-label one-hot when only a scalar label is available.
        label_multi_hot = False
        if 'soft_labels' in df.columns and hasattr(df['soft_labels'].iloc[0], '__len__'):
            df['_strat_label'] = df['soft_labels'].apply(
                lambda v: (np.asarray(v, dtype=float) > 0.0).astype(int).tolist()
            )
            label_multi_hot = True
        elif 'hard_label' in df.columns:
            df['_strat_label'] = df['hard_label']
        else:
            labels = df['label']
            if hasattr(labels.iloc[0], '__len__') and len(labels.iloc[0]) > 1:
                df['_strat_label'] = labels.apply(lambda x: int(np.argmax(x)))
            else:
                df['_strat_label'] = labels

        if 'subject_id' not in df.columns:
            print("No subject_id column → using sample-based stratification")
            df.drop('_strat_label', axis=1, inplace=True)
            return self._add_sample_based_stratification(df)

        n_subjects = df['subject_id'].nunique()
        print(f"Found {n_subjects} subjects")

        # NO CV. For <10 subjects we can't carve 10 non-empty subject folds, so
        # build ONE 80/10/10 Sechidis split and encode it train->0, val->8,
        # test->9 (max strat_fold = 9 => n_folds = 10 => is_cv = False => single
        # run). Datasets with >=10 subjects keep the 10-equal-fold encoding below,
        # which is itself a single 8:1:1 split (test=fold 9, val=fold 8).
        if n_subjects < 10:
            parts = np.asarray(stratified_subsets(
                df, col_label='_strat_label', subset_ratios=[0.8, 0.1, 0.1],
                col_group='subject_id', label_multi_hot=label_multi_hot,
                random_seed=42))
            # Guarantee non-empty val (1) and test (2): if a 10% bucket rounded
            # to empty, move one whole train subject into it (keeps subjects intact).
            subj = df['subject_id'].to_numpy()
            for target in (2, 1):
                if np.any(parts == target):
                    continue
                train_subs = np.unique(subj[parts == 0])
                if len(train_subs):
                    parts[subj == train_subs[-1]] = target
            fold = np.zeros(len(df), dtype=int)
            fold[parts == 1] = 8
            fold[parts == 2] = 9
            df['strat_fold'] = fold
            n_test = int(df.loc[fold == 9, 'subject_id'].nunique())
            n_val = int(df.loc[fold == 8, 'subject_id'].nunique())
            print(f"Using a SINGLE 8:1:1 split (NO CV), subject-grouped "
                  f"({n_subjects} subj -> train/val/test "
                  f"{n_subjects - n_val - n_test}/{n_val}/{n_test}); folds 0/8/9 "
                  f"=> is_cv=False.")
            fps = df.groupby('subject_id')['strat_fold'].nunique()
            leaked = fps[fps > 1]
            if len(leaked) > 0:
                raise RuntimeError(f"SUBJECT LEAKAGE: {leaked.to_dict()}")
            df.drop('_strat_label', axis=1, inplace=True)
            return df

        # >= 10 subjects: 10 stratified folds, used as a single 8:1:1 split.
        n_folds = 10
        subset_ratios = [1.0 / n_folds] * n_folds
        print(f"Using {n_folds} stratified folds ({'multi-label' if label_multi_hot else 'single-label'}, "
              f"subject-grouped) -> single 8:1:1 split (test=fold 9, val=fold 8)")

        # Use Sechidis 2011 multi-label stratification.
        fold_assignments = stratified_subsets(
            df,
            col_label='_strat_label',
            subset_ratios=subset_ratios,
            col_group='subject_id',
            label_multi_hot=label_multi_hot,
            random_seed=42
        )

        df['strat_fold'] = fold_assignments

        # Post-process: Sechidis is greedy and can leave a small fold empty when
        # its target count rounds below 1 subject (e.g. 70/20/10 with 14
        # subjects -> test target 1.0, and a single rare-label subject can crowd
        # train instead). Donate from the largest fold until every expected fold
        # has at least one subject. Keep this conservative -- one donation per
        # empty fold, picking the donor's most-populous label-bucket subject.
        for empty_fold in range(n_folds):
            if (df['strat_fold'] == empty_fold).any():
                continue
            fold_sizes = df.groupby('strat_fold')['subject_id'].nunique()
            donor_fold = int(fold_sizes.idxmax())
            donor_rows = df[df['strat_fold'] == donor_fold]
            # Pick a donor subject from the largest fold. For single-label
            # _strat_label we prefer the most over-represented class (least
            # harmful to remove); for multi-label (list/array _strat_label,
            # which is unhashable for value_counts) just take the first subject.
            sample_label = donor_rows['_strat_label'].iloc[0]
            if isinstance(sample_label, (list, np.ndarray)):
                donor_subject = donor_rows['subject_id'].iloc[0]
            else:
                target_label = donor_rows['_strat_label'].value_counts().idxmax()
                donor_subject = donor_rows.loc[
                    donor_rows['_strat_label'] == target_label, 'subject_id'].iloc[0]
            df.loc[df['subject_id'] == donor_subject, 'strat_fold'] = empty_fold
            print(f"  Note: rebalanced subject {donor_subject!r} "
                  f"fold {donor_fold} -> {empty_fold} (empty fold filled)")

        # Guard: if a fold is still empty after rebalancing, fail loudly rather
        # than silently break evaluation downstream.
        assigned_folds = {int(f) for f in df['strat_fold'].unique()}
        missing_folds = set(range(n_folds)) - assigned_folds
        if missing_folds:
            raise RuntimeError(
                f"Stratification left fold(s) {sorted(missing_folds)} empty "
                f"(n_subjects={n_subjects}, n_folds={n_folds}). Every fold must "
                f"contain at least one subject. Try a different random_seed or "
                f"fewer folds."
            )

        # --- Per-fold class coverage + best-effort val/test completeness -----
        # We keep all classes, so a class performed by only a few subjects can
        # be absent from some folds. Report coverage, and for the single-split
        # case (>=10 subjects: test=K-1, val=K-2) reorder fold IDs so the two
        # MOST class-complete folds land in the val/test slots — directly
        # serving "ensure val and test have all classes" where achievable.
        # For CV (<10 subjects) every fold rotates as test, so we can't
        # cherry-pick; we only report (and the macro-AUROC averages over folds).
        num_classes = None
        if 'soft_labels' in df.columns and hasattr(df['soft_labels'].iloc[0], '__len__'):
            num_classes = len(df['soft_labels'].iloc[0])

        if num_classes:
            def _fold_classes(fold_id):
                present = set()
                for v in df.loc[df['strat_fold'] == fold_id, 'soft_labels']:
                    present |= set(np.where(np.asarray(v, dtype=float) > 0)[0].tolist())
                return present

            coverage = {f: _fold_classes(f) for f in range(n_folds)}

            if n_subjects >= 10 and n_folds >= 3:
                # Map least-complete -> 0 ... most-complete -> K-1 (stable by id).
                order_asc = sorted(range(n_folds),
                                   key=lambda f: (len(coverage[f]), f))
                old_to_new = {old: new for new, old in enumerate(order_asc)}
                df['strat_fold'] = df['strat_fold'].map(old_to_new)
                coverage = {old_to_new[f]: cov for f, cov in coverage.items()}
                print("  Reordered folds so the most class-complete folds are "
                      "val (K-2) and test (K-1).")

            full = set(range(num_classes))
            for f in range(n_folds):
                miss = sorted(full - coverage[f])
                tag = "complete" if not miss else f"MISSING classes {miss}"
                print(f"    fold {f}: {len(coverage[f])}/{num_classes} classes — {tag}")

            if n_subjects >= 10:
                for slot, fid in (("test", n_folds - 1), ("val", n_folds - 2)):
                    miss = sorted(full - coverage[fid])
                    if miss:
                        print(f"  WARNING: {slot} fold {fid} still MISSING classes "
                              f"{miss} (no subject performs them in any candidate "
                              f"fold). Per-class AUROC for these will be undefined "
                              f"and contribute 0.5 to the macro for this split.")

        # Clean up temporary column
        df.drop('_strat_label', axis=1, inplace=True)

        # --- HARD anti-leakage guard --------------------------------------
        # Every subject must live in exactly ONE fold. Sechidis stratifies at
        # the subject-group level (col_group='subject_id'), so all rows of a
        # subject share a fold, and the fold reorder above is a uniform
        # permutation — but assert it explicitly so any future change that
        # splits a subject across folds (which would leak between train/val/test)
        # fails loudly at prep time instead of silently inflating scores.
        folds_per_subject = df.groupby('subject_id')['strat_fold'].nunique()
        leaked = folds_per_subject[folds_per_subject > 1]
        if len(leaked) > 0:
            raise RuntimeError(
                f"SUBJECT LEAKAGE: {len(leaked)} subject(s) span multiple folds "
                f"{leaked.to_dict()}. Each subject must be in exactly one fold so "
                f"train/val/test stay disjoint. This is a stratification bug."
            )
        print(f"  Anti-leakage check OK: all {df['subject_id'].nunique()} subjects "
              f"each confined to a single fold.")

        # Verify stratification
        fold_counts = df['strat_fold'].value_counts().sort_index()
        print(f"Fold distribution: {fold_counts.to_dict()}")

        # Check subject distribution
        subjects_per_fold = df.groupby('strat_fold')['subject_id'].nunique()
        print(f"Subjects per fold: {subjects_per_fold.to_dict()}")

        return df

    def _add_split_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add an informational ``split`` column showing the cv_fold=0 view.

        The REAL train/val/test assignment is resolved at train time from
        ``strat_fold`` + ``--cv-fold`` (see lite.base.Main_Lite.setup). This
        column just records the default-fold (cv_fold=0) layout so a glance at
        df_memmap.pkl is interpretable:

        - K >= 10 (single 8:1:1 split): test = K-1, val = K-2, train = 0..K-3.
        - K <  10 (K-fold CV, cv_fold=0 view): test = 0, val = 1, train = 2..K-1.
        """
        df = df.copy()
        K = int(df['strat_fold'].max()) + 1
        df['split'] = 'unknown'

        if K >= 10:
            test_fold, val_fold = K - 1, K - 2
            print(f"  {K} folds -> single 8:1:1 split "
                  f"(train=0..{K-3}, val={val_fold}, test={test_fold})")
        else:
            test_fold, val_fold = 0, 1 % K
            print(f"  {K} folds -> {K}-fold CV; cv_fold=0 view "
                  f"(test={test_fold}, val={val_fold}, train=rest)")

        df.loc[df['strat_fold'] == test_fold, 'split'] = 'test'
        df.loc[df['strat_fold'] == val_fold, 'split'] = 'val'
        df.loc[~df['strat_fold'].isin([test_fold, val_fold]), 'split'] = 'train'

        if (df['split'] == 'unknown').any():
            print(f"WARNING: Found {(df['split'] == 'unknown').sum()} samples with unknown split")

        return df

    def _filter_classes(self, all_labels, data_records, drop_incomplete=False):
        """Drop dead/unwanted activity classes from the label space (annotation mode).

        Two kinds of removal, computed from the per-frame labels:
          - GLOBALLY-ABSENT classes (present in NO subject — zero positives
            anywhere) are ALWAYS removed. They are label-space artifacts that
            can't be trained or evaluated (per-class AUROC is permanently
            undefined). This is unconditionally safe.
          - INCOMPLETE classes (present in some subjects but not all) are removed
            only when ``drop_incomplete=True`` (loader opt-in). Off by default —
            we prefer to keep partially-observed activities.

        Surviving classes are renumbered to a contiguous 0..K-1 index; removed
        classes' frames become -1 (the pad/ignore sentinel that
        SequenceToSampleLabelTransform skips). ``soft_labels`` / ``hard_label`` /
        ``label`` are recomputed over the surviving label space, and
        ``self.activity_labels`` is shrunk so the saved ``lbl_itos`` matches.

        Safety guard: never reduces below 2 classes.

        Returns (all_labels, data_records), possibly remapped.
        """
        import numpy as np
        if not all_labels:
            return all_labels, data_records

        subjects = {r.get('subject_id') for r in data_records}
        n_subjects = len(subjects)

        # Classes present per subject (from the per-frame labels).
        subj_classes = {}
        for rec, lab in zip(data_records, all_labels):
            present = {int(c) for c in np.unique(lab) if c >= 0}
            subj_classes.setdefault(rec.get('subject_id'), set()).update(present)

        # Universe = the declared label space (activity_labels keys), so a class
        # that appears nowhere is still detected as globally-absent.
        universe = set(int(k) for k in self.activity_labels.keys())
        all_present = set().union(*subj_classes.values()) if subj_classes else set()
        universe |= all_present  # in case labels exceed declared activity_labels

        absent = sorted(universe - all_present)                 # zero positives anywhere
        if drop_incomplete and n_subjects > 1:
            keep = sorted(c for c in all_present
                          if all(c in cs for cs in subj_classes.values()))
            incomplete = sorted(all_present - set(keep))
        else:
            keep = sorted(all_present)
            incomplete = []

        removed = sorted(set(universe) - set(keep))
        if not removed:
            print(f"  Class filtering: all {len(universe)} declared classes are "
                  f"present (globally) and complete; nothing removed")
            return all_labels, data_records

        if len(keep) < 2:
            print(f"  Class filtering: SKIPPED — would leave {len(keep)} class(es) "
                  f"(<2). absent={absent} incomplete={incomplete}. Keeping all.")
            return all_labels, data_records

        reasons = []
        if absent:
            reasons.append(f"absent (no positives anywhere): {absent}")
        if incomplete:
            reasons.append(f"incomplete (not in all {n_subjects} subjects): {incomplete}")
        print(f"  Class filtering: keeping {len(keep)} classes {keep}, "
              f"removing {len(removed)} {removed} — " + "; ".join(reasons))

        remap = {old: new for new, old in enumerate(keep)}

        def _remap_frame(arr):
            arr = np.asarray(arr, dtype=np.int32)
            out = np.full(len(arr), -1, dtype=np.int32)
            for old, new in remap.items():
                out[arr == old] = new
            return out

        new_labels = [_remap_frame(lab) for lab in all_labels]

        # Recompute per-segment soft/hard labels over the surviving K classes.
        K = len(keep)
        for rec, lab in zip(data_records, new_labels):
            valid = lab[lab >= 0]
            soft = np.zeros(K, dtype=np.float32)
            if len(valid) > 0:
                for c in range(K):
                    soft[c] = np.sum(valid == c) / len(valid)
            if 'soft_labels' in rec:
                rec['soft_labels'] = soft
            hard = int(np.argmax(soft)) if len(valid) else -1
            if 'hard_label' in rec:
                rec['hard_label'] = hard
            if 'label' in rec and isinstance(rec.get('label'), (int, np.integer)):
                rec['label'] = hard

        # Shrink + renumber activity_labels to the surviving classes.
        old_labels = dict(self.activity_labels)
        self.activity_labels = {new: old_labels.get(old, str(old))
                                for new, old in enumerate(keep)}
        print(f"    Label space: {len(old_labels)} -> {K} classes "
              f"({list(self.activity_labels.values())})")
        return new_labels, data_records

    def _remove_incomplete_classes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        [LEGACY — superseded by _filter_classes for annotation mode.]
        Remove activity classes not performed by all subjects.
        Following paper methodology for small datasets (< 10 subjects).
        """
        if 'subject_id' not in df.columns:
            return df

        n_subjects = df['subject_id'].nunique()

        # Get label for each sample (handle both single and multi-label cases)
        if 'hard_label' in df.columns:
            labels = df['hard_label']
        elif 'label' in df.columns:
            labels_col = df['label']
            if hasattr(labels_col.iloc[0], '__len__') and len(labels_col.iloc[0]) > 1:
                # Multi-label: convert to single label by taking argmax
                labels = labels_col.apply(lambda x: int(np.argmax(x)))
            else:
                labels = labels_col
        else:
            return df

        # Count how many subjects performed each activity class
        df_temp = df.copy()
        df_temp['_temp_label'] = labels

        # Get unique combinations of subject and activity
        subject_activity_counts = df_temp.groupby('_temp_label')['subject_id'].nunique()

        # Find classes performed by all subjects
        complete_classes = subject_activity_counts[subject_activity_counts == n_subjects].index.tolist()
        incomplete_classes = subject_activity_counts[subject_activity_counts < n_subjects].index.tolist()

        if incomplete_classes:
            print(f"  Removing {len(incomplete_classes)} classes not performed by all subjects")
            print(f"    Incomplete classes: {incomplete_classes}")
            print(f"    Keeping {len(complete_classes)} complete classes: {complete_classes}")

            # Remove samples with incomplete classes
            mask = df_temp['_temp_label'].isin(complete_classes)
            df = df[mask].copy()

            print(f"    Dataset reduced from {len(df_temp)} to {len(df)} samples")

        return df

    def _add_sample_based_stratification(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sample-based stratification fallback (only if no subject info)."""

        from sklearn.model_selection import StratifiedKFold
        import numpy as np

        df = df.copy()
        df['strat_fold'] = -1

        # Label handling
        if 'hard_label' in df.columns:
            y = df['hard_label'].values
        else:
            labels = df['label']
            if hasattr(labels.iloc[0], '__len__') and len(labels.iloc[0]) > 1:
                y = np.array([int(np.argmax(lbl)) for lbl in labels])
            else:
                y = labels.values

        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

        for fold, (_, val_idx) in enumerate(skf.split(df, y)):
            df.loc[val_idx, 'strat_fold'] = fold

        return df

    def load_from_existing_memmap(self, output_dir: Union[str, Path] = None) -> pd.DataFrame:
        """Load dataset from existing memmap."""
        if output_dir is None:
            output_dir = Path.cwd() / "processed" / self.dataset_name
        else:
            output_dir = Path(output_dir)
        
        from clinical_ts.data.time_series_dataset_utils import load_dataset
        
        # Load using standard load_dataset (looks for df_memmap.pkl)
        df, lbl_itos, mean, std = load_dataset(
            target_root=output_dir,
            df_filename="df_memmap.pkl"
        )
        
        self.df = df
        self.lbl_itos = lbl_itos
        self.mean = mean
        self.std = std
        
        print(f"Loaded dataset: {len(self.df)} segments")
        print(f"Columns: {list(self.df.columns)}")
        print(f"Data column dtype: {self.df['data'].dtype}")
        
        return self.df
    
    def create_timeseries_config(self, output_size: int, output_dir: Union[str, Path] = None, **kwargs) -> TimeSeriesDatasetConfig:
        if self.df is None:
            raise ValueError("Must call create_unified_memmap() or load_from_existing_memmap() first")
        
        if output_dir is None:
            data_folder = Path.cwd() / "processed" / self.dataset_name
        else:
            data_folder = Path(output_dir)
            
        unified_memmap_path = data_folder / "memmap.npy"
        unified_label_path = data_folder / "memmap_label.npy"
        
        if not unified_memmap_path.exists():
            raise FileNotFoundError(f"Unified memmap not found: {unified_memmap_path}")
        
        return TimeSeriesDatasetConfig(
            df=self.df,
            output_size=output_size,
            chunk_length=kwargs.get('chunk_length', 0),
            min_chunk_length=kwargs.get('min_chunk_length', 50),
            random_crop=kwargs.get('random_crop', True),
            data_folder=data_folder,
            memmap_filename=unified_memmap_path,
            memmap_label_filename=unified_label_path if unified_label_path.exists() else None,
            annotation=unified_label_path.exists(),
            col_data="data",
            col_lbl="label",
            transforms=kwargs.get('transforms'),
            **{k: v for k, v in kwargs.items() if k not in [
                'chunk_length', 'min_chunk_length', 'random_crop', 'transforms', 'output_dir'
            ]}
        )

    def create_dataset(self, config: TimeSeriesDatasetConfig) -> TimeSeriesDataset:
        """Create TimeSeriesDataset."""
        return TimeSeriesDataset(config)

