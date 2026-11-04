"""
Temporal Data Splitter

Implements train/validation/test splits that respect temporal structure
and prevent information leakage.

Critical Design Decision:
- NEVER split within a file (would leak temporal information)
- Split at file level to ensure independence
- Stratify by condition to maintain class balance
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .loader import VibrationSample


@dataclass
class DataSplit:
    """Container for train/val/test splits with metadata."""
    
    train: List[VibrationSample]
    val: List[VibrationSample]
    test: List[VibrationSample]
    
    # Metadata for reproducibility
    split_seed: int
    split_method: str
    train_file_ids: List[str]
    val_file_ids: List[str]
    test_file_ids: List[str]
    
    def __repr__(self) -> str:
        return (
            f"DataSplit(train={len(self.train)}, val={len(self.val)}, "
            f"test={len(self.test)}, method='{self.split_method}')"
        )
    
    def get_class_distribution(self) -> Dict[str, Dict[str, int]]:
        """Get class distribution for each split."""
        distribution = {}
        
        for split_name, samples in [
            ("train", self.train),
            ("val", self.val),
            ("test", self.test),
        ]:
            counts = {}
            for sample in samples:
                counts[sample.condition] = counts.get(sample.condition, 0) + 1
            distribution[split_name] = counts
        
        return distribution


class TemporalSplitter:
    """
    Splits vibration data respecting temporal boundaries.
    
    Key Principles:
    1. Each file is an atomic unit (no within-file splits)
    2. Stratification by fault condition
    3. Optional temporal ordering (if timestamps available)
    4. Reproducible with seed
    
    Example:
        splitter = TemporalSplitter(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        split = splitter.split(samples, seed=42)
    """
    
    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ):
        """
        Initialize splitter with split ratios.
        
        Args:
            train_ratio: Fraction for training set
            val_ratio: Fraction for validation set
            test_ratio: Fraction for test set
        """
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
            raise ValueError(
                f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
            )
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
    
    def _get_unique_files(
        self, samples: List[VibrationSample]
    ) -> Dict[str, List[VibrationSample]]:
        """Group samples by unique file identifier."""
        file_groups = {}
        
        for sample in samples:
            # Use condition + axis + file stem as unique identifier
            # This ensures X, Y, Z from same measurement stay together
            base_id = f"{sample.condition}_{sample.file_path.stem}"
            
            if base_id not in file_groups:
                file_groups[base_id] = []
            file_groups[base_id].append(sample)
        
        return file_groups
    
    def split(
        self,
        samples: List[VibrationSample],
        seed: int = 42,
        respect_timestamp: bool = True,
    ) -> DataSplit:
        """
        Split samples into train/val/test sets.
        
        Args:
            samples: List of VibrationSample objects
            seed: Random seed for reproducibility
            respect_timestamp: If True and every file group has a timestamp,
                assign each class's earliest groups to train and latest to test.
                Otherwise groups are shuffled within class.

        Note:
            With ~10 groups per class, val/test hold only 1-3 groups per class.
            Use ``src.evaluation.protocol.grouped_cv`` for model selection and
            ``src.evaluation.holdout`` for the frozen final test set.
            
        Returns:
            DataSplit with train, val, test lists
        """
        rng = np.random.default_rng(seed)

        # Group by unique file (X/Y/Z of one M(k) stay together)
        file_groups = self._get_unique_files(samples)
        file_ids = list(file_groups.keys())
        file_conditions = [file_groups[fid][0].condition for fid in file_ids]

        # Group time = median over its axis files (axes are separate recordings)
        def group_time(fid):
            ts = [s.metadata.timestamp for s in file_groups[fid] if s.metadata.timestamp is not None]
            return pd.Series(pd.to_datetime(ts)).median() if ts else None

        times = [group_time(fid) for fid in file_ids]
        temporal = respect_timestamp and all(t is not None for t in times)

        condition_indices: Dict[str, List[int]] = {}
        for i, cond in enumerate(file_conditions):
            condition_indices.setdefault(cond, []).append(i)

        train_indices, val_indices, test_indices = [], [], []
        for indices in condition_indices.values():
            if temporal:
                # Earliest recordings train, latest test: a within-session
                # "future data" check. Classes are recorded in separate
                # sessions, so this can never be a cross-class temporal split.
                indices = sorted(indices, key=lambda i: times[i])
            else:
                indices = list(rng.permutation(indices))
            n_cond = len(indices)
            n_cond_train = max(1, int(n_cond * self.train_ratio))
            n_cond_val = max(1, int(n_cond * self.val_ratio))

            train_indices.extend(indices[:n_cond_train])
            val_indices.extend(indices[n_cond_train:n_cond_train + n_cond_val])
            test_indices.extend(indices[n_cond_train + n_cond_val:])

        # Collect samples
        train_samples = []
        val_samples = []
        test_samples = []
        
        train_file_ids = [file_ids[i] for i in train_indices]
        val_file_ids = [file_ids[i] for i in val_indices]
        test_file_ids = [file_ids[i] for i in test_indices]
        
        for fid in train_file_ids:
            train_samples.extend(file_groups[fid])
        for fid in val_file_ids:
            val_samples.extend(file_groups[fid])
        for fid in test_file_ids:
            test_samples.extend(file_groups[fid])
        
        return DataSplit(
            train=train_samples,
            val=val_samples,
            test=test_samples,
            split_seed=seed,
            split_method="temporal_within_class" if temporal else "stratified_random_file_level",
            train_file_ids=train_file_ids,
            val_file_ids=val_file_ids,
            test_file_ids=test_file_ids,
        )
    
    def cross_validation_splits(
        self,
        samples: List[VibrationSample],
        n_folds: int = 5,
        seed: int = 42,
    ) -> List[Tuple[List[VibrationSample], List[VibrationSample]]]:
        """
        Generate cross-validation folds at file level.
        
        Uses StratifiedGroupKFold to:
        - Keep all samples from same file together
        - Maintain class balance across folds
        
        Args:
            samples: List of VibrationSample objects
            n_folds: Number of CV folds
            seed: Random seed
            
        Returns:
            List of (train, val) tuples
        """
        file_groups = self._get_unique_files(samples)
        file_ids = list(file_groups.keys())
        
        # Create arrays for sklearn
        X = np.arange(len(file_ids))  # Dummy features
        y = np.array([file_groups[fid][0].condition for fid in file_ids])
        groups = np.arange(len(file_ids))  # Each M(k) group (all axes) is one CV group
        
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        
        folds = []
        for train_idx, val_idx in cv.split(X, y, groups):
            train_samples = []
            val_samples = []
            
            for i in train_idx:
                train_samples.extend(file_groups[file_ids[i]])
            for i in val_idx:
                val_samples.extend(file_groups[file_ids[i]])
            
            folds.append((train_samples, val_samples))
        
        return folds


def validate_no_leakage(split: DataSplit) -> bool:
    """
    Verify that no file appears in multiple splits (sanity check).
    
    Args:
        split: DataSplit to validate
        
    Returns:
        True if valid (no leakage)
        
    Raises:
        ValueError if leakage detected
    """
    all_file_ids = set()
    
    for _split_name, file_ids in [
        ("train", split.train_file_ids),
        ("val", split.val_file_ids),
        ("test", split.test_file_ids),
    ]:
        for fid in file_ids:
            if fid in all_file_ids:
                raise ValueError(
                    f"Data leakage detected: file '{fid}' appears in multiple splits"
                )
            all_file_ids.add(fid)
    
    return True
