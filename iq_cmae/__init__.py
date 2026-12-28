"""IQ-CMAE for multi-modal signal classification."""
from .models import Encoder, FeatureEncoder, FeatureIQCMAE, IQCMAE

__version__ = "1.0.0"
__all__ = ["Encoder", "IQCMAE", "FeatureEncoder", "FeatureIQCMAE"]
