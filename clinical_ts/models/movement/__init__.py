"""Movement-data foundation models for the fm-benchmarking project.

Each foundation model lives in its own module:
    common      - shared building blocks (QueryAttentionHead, ...)
    normwear    - NormWear (CWT + ViT) and NormWearClassifier
    unimts      - UniMTS (ST-GCN) and UniMTSClassifier
    tinyhar     - TinyHAR lightweight HAR baseline
    eldernet    - ElderNet classifier (wrist accelerometer SSL)
    oxfordssl   - Oxford SSL-Wearables classifier

The public classes are re-exported here so callers can simply do
``from clinical_ts.models.movement import UniMTSClassifier`` etc.
"""
from .common import LearnableQueryAttentionPool1d, QueryAttentionHead
from .normwear import NormWear, NormWearModel, NormWearClassifier
from .unimts import UniMTSClassifier, UniMTSST_GCN_18, _ScaleAccChannels
from .tinyhar import TinyHAR
from .eldernet import ElderNetClassifier
from .oxfordssl import OxfordSSLClassifier

__all__ = [
    "LearnableQueryAttentionPool1d",
    "QueryAttentionHead",
    "NormWear",
    "NormWearModel",
    "NormWearClassifier",
    "UniMTSClassifier",
    "UniMTSST_GCN_18",
    "_ScaleAccChannels",
    "TinyHAR",
    "ElderNetClassifier",
    "OxfordSSLClassifier",
]
