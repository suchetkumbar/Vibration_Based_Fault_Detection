"""
Signal preprocessing module.

Provides deterministic signal conditioning before feature extraction:
- Noise handling
- Filtering
- Normalization
- Stationarity analysis
"""

from .signal_processor import SignalProcessor
from .stationarity import StationarityAnalyzer

__all__ = ["SignalProcessor", "StationarityAnalyzer"]
