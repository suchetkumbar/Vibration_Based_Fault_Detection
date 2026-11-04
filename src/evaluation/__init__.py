"""
Evaluation framework for fault diagnosis models.

Goes beyond simple accuracy to assess:
- False negative rates (missed faults)
- Probability calibration
- Robustness to noise
- Class confusion patterns

Protocol (see docs/EVALUATION.md):
- ``protocol.grouped_cv``: repeated file-grouped CV with out-of-fold probabilities
- ``protocol.evaluate_cv``: metrics + calibration per repeat
- ``holdout``: frozen final test set of file groups
"""

from .calibration import CalibrationAnalyzer
from .holdout import load_holdout, missing_holdout_ids, select_holdout, split_dev_holdout
from .metrics import FaultDiagnosisMetrics
from .protocol import CVResult, ProtocolReport, evaluate_cv, grouped_cv, summarize
from .robustness import RobustnessAnalyzer

__all__ = [
    "FaultDiagnosisMetrics",
    "RobustnessAnalyzer",
    "CalibrationAnalyzer",
    "CVResult",
    "ProtocolReport",
    "evaluate_cv",
    "grouped_cv",
    "summarize",
    "load_holdout",
    "missing_holdout_ids",
    "select_holdout",
    "split_dev_holdout",
]
