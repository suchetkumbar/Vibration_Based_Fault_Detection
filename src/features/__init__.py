"""
Feature extraction module for vibration signals.

Provides physically meaningful features across three domains:
- Time domain: Statistical measures of waveform
- Frequency domain: Spectral characteristics
- Time-frequency domain: Transient and non-stationary analysis

Plus aggregation from window level to file level and late axis fusion.
"""

from .aggregation import (
    aggregate_windows,
    build_window_table,
    feature_columns,
    fuse_axes,
)
from .extractor import FeatureExtractor, FeatureSet
from .frequency_domain import FrequencyDomainFeatures
from .time_domain import TimeDomainFeatures
from .time_frequency import TimeFrequencyFeatures

__all__ = [
    "TimeDomainFeatures",
    "FrequencyDomainFeatures",
    "TimeFrequencyFeatures",
    "FeatureExtractor",
    "FeatureSet",
    "build_window_table",
    "aggregate_windows",
    "fuse_axes",
    "feature_columns",
]
