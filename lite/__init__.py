"""Lightning training package for the fm-benchmarking project.

Module layout:
    lite.cli         - argument parser definitions
    lite.fm_wrapper  - FMWrapperBase, the base class for foundation-model wrappers
    lite.base        - Main_Lite, the shared LightningModule base class
    lite.movement    - Main_Lite_Movement, the movement-specific LightningModule

The entry point lives in ``main.py`` at the repository root.
"""
