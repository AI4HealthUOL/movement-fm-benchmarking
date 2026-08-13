"""
Unified dataset loaders for wearable sensor data.

This package provides dataset-specific loaders that all inherit from UnifiedMemmapDataLoader.
Each dataset class handles preprocessing, memmap creation, and configuration for different
wearable sensor datasets used in human activity recognition research.

Available datasets:
- HAR70Plus: Activity recognition for elderly individuals
- HARTH: Human Activity Recognition Trondheim dataset
- DualSleep: Sleep monitoring dataset
- KFall: Fall detection dataset
- PAMAP2: Physical Activity Monitoring dataset
- StressedNurses: Stress detection in healthcare workers
- USCHAD: USC Human Activity Dataset
- WESAD: Wearable Stress and Affect Detection
- Sisfall: Fall detection dataset
- Opportunity: Activity recognition in a home environment
- Realworld: Real-world activity recognition dataset
- WISDM: Wireless Sensor Data Mining

Usage:
    # Import individual dataset loaders
    from datasets import PAMAP2DataLoader, HAR70PlusDataLoader

    # Or import all at once
    from datasets import *

    # Create a loader instance
    loader = PAMAP2DataLoader(data_path="/path/to/data")

    # Process and create memmap
    df = loader.create_unified_memmap(output_dir="/path/to/output")
"""

# Import base class
from .base import UnifiedMemmapDataLoader

# Import all dataset loaders
from .har70plus import HAR70PlusDataLoader
from .harth import HARTHDataLoader
from .dualsleep import DualSleepDataLoader
from .kfall import KFallDataLoader
from .pamap2 import PAMAP2DataLoader
from .uschad import USCHADDataLoader
from .wesad import WESADDataLoader
from .sisfall import SisfallDataLoader
from .realworld import RealworldDataLoader
from .realworld_per_position import RealworldPerPositionDataLoader
from .wisdm2019 import WISDM2019DataLoader

# Import utility functions
from .utils import (
    add_demographic_stratified_folds,
    prepare_demographics_dataset,
    create_dataloader,
)

# Define what gets imported with "from datasets import *"
__all__ = [
    'UnifiedMemmapDataLoader',
    'HAR70PlusDataLoader',
    'HARTHDataLoader',
    'DualSleepDataLoader',
    'KFallDataLoader',
    'PAMAP2DataLoader',
    'USCHADDataLoader',
    'WESADDataLoader',
    'SisfallDataLoader',
    'RealworldDataLoader',
    'RealworldPerPositionDataLoader',
    'WISDM2019DataLoader',
    # Utility functions
    'add_demographic_stratified_folds',
    'prepare_demographics_dataset',
    'create_dataloader',
]

# Version info
__version__ = '1.0.0'
