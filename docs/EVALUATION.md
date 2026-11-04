# Evaluation protocol

This is how every model in this repo is scored. Code: `src/evaluation/protocol.py`, `src/evaluation/holdout.py`.

## Units

| Term | Meaning |
|---|---|
| file | one CSV: one condition, one axis, one recording `M(k)` |
| group (`group_id`) | `condition_M(k)`: all axes of one recording. **The atomic unit for every split.** |
| window | 1024-sample segment of a file (`configs/features.yaml`) |

The axes of a group were recorded minutes apart (docs/eda/REPORT.md §4). They are still kept together so that no recording is ever on both sides of a split.

## 1. Frozen holdout

`configs/holdout.yaml` was created once by `python scripts/make_holdout.py`, which picks the **latest-recorded 20% of groups per class** (minimum 2):

| class | dev groups | holdout groups |
|---|---|---|
| Cracking | 8 | 2 |
| Ideal | 8 | 2 |
| Offset_Pulley | 8 | 2 |
| Wear | 16 | 4 |

Rules:
- Nothing used for model selection (feature choice, model family, hyperparameters, calibration, thresholds) may look at holdout groups. Scripts call `split_dev_holdout()` first.
- The holdout is scored **once per final candidate** (`scripts/evaluate.py`, which logs every look). Report that number next to the dev-CV number. Do not iterate on it.
- `make_holdout.py` refuses to overwrite the file. `--force` makes earlier holdout scores incomparable.

**What it measures:** within-session extrapolation to later recordings, which is the closest thing to "future data" this dataset has. Each class was recorded in its own session, so it **cannot** measure transfer to a new session. Note also that all 4 Wear holdout groups come from the second Wear sub-session (04:00–04:22, odd M(k)). Wear's first sub-session (03:00–03:35) is represented only in dev.

## 2. Development CV (model selection)

`grouped_cv(estimator, X, y, groups, n_splits=5, n_repeats=R)`:
- Repeated `StratifiedGroupKFold` on `group_id`, with a different shuffle per repeat. It asserts that no group appears in both train and test.
- It returns **out-of-fold probabilities** per repeat, so every metric is computed after the fact.
- Scaling, feature selection, tuning and calibration must sit **inside** the estimator (a `Pipeline` or inner CV) so they are fit on the training folds only.

Granularities (pick per model, report all that apply):

| level | rows | how |
|---|---|---|
| window | windows | one prediction per window |
| **window->file** (primary) | files | geometric mean of a file's window OOF probabilities (`CVResult.aggregate(file_id)`; commutes with temperature scaling) |
| file (per axis) | files | model trained on per-file mean/std features |
| fused XYZ | groups | per-axis file features side by side (complete groups only, high variance) |

**Primary metric:** window->file **balanced accuracy, mean ± std over repeats**. Wear has 2× the groups of the other classes, so plain accuracy is secondary.

## 3. Metrics (`evaluate_cv`)

For each repeat, `FaultDiagnosisMetrics` and `CalibrationAnalyzer` compute:
- balanced accuracy, accuracy, macro F1, per-class recall;
- `fault_detection_rate` (a fault predicted as *any* fault) and `healthy_specificity`;
- `log_loss` and the multi-class `brier_score` (sum over classes; a uniform guess scores 0.75);
- ECE, MCE, mean confidence, overconfidence rate (10 bins).

These are summarized as mean ± std over repeats. The report also pools the confusion matrix over repeats, and lists the misclassified rows under the repeat-averaged probabilities, most confident first.

## 4. Reference baseline

`python scripts/cv_baseline.py` → `docs/experiments/baseline_cv.md` (RF 300, balanced, 5 repeats, dev set only):

| level | balanced acc |
|---|---|
| window | 0.639 ± 0.042 |
| **window->file** | **0.666 ± 0.057** |
| file (per axis) | 0.589 ± 0.041 |
| fused XYZ | 0.736 ± 0.086 |

Notes:
- The dev-only numbers are higher than the all-data numbers in `ablation_dc.md` (window->file 0.616, arithmetic-mean aggregation). The groups removed for the holdout are the latest recordings. Whether they really are harder will show only when the holdout is scored.
- The most confident errors are Wear groups predicted as Cracking: M(9) on all three axes, plus M(4), M(6) and M(8). Ideal↔Offset_Pulley is the other main confusion.
- Window-level ECE is 0.07, but window->file aggregation raises it to 0.12 (the aggregated probabilities are under-confident). Calibration should be checked at the level that is deployed.

## 5. Holdout result for the selected model

Scored once: RF pooled reached **0.354** at file level and **0.438** at recording level on the holdout, against dev CV 0.666 and 0.838. 17 of 21 holdout errors predict the class that was *recorded next* in time. The model has largely learned within-day drift. Details are in docs/experiments/model_selection.md. Every holdout look is logged in `outputs/holdout_log.jsonl`.

## 6. Other splitters

`src.data.TemporalSplitter.split(respect_timestamp=True)` now sorts each class's groups by time: earliest go to train, latest to test. Before, a shuffle silently undid the sort. With about 10 groups per class it yields only 1–3 test groups per class, so it is a sanity check, not the protocol.
