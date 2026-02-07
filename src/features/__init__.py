"""
Feature extraction module for vibration signals.

Provides physically meaningful features across three domains:
- Time domain: Statistical measures of waveform
- Frequency domain: Spectral characteristics
- Time-frequency domain: Transient and non-stationary analysis
"""

from .time_domain import TimeDomainFeatures
from .frequency_domain import FrequencyDomainFeatures
from .time_frequency import TimeFrequencyFeatures
from .extractor import FeatureExtractor, FeatureSet

__all__ = [
    "TimeDomainFeatures",
    "FrequencyDomainFeatures",
    "TimeFrequencyFeatures",
    "FeatureExtractor",
    "FeatureSet",
]
