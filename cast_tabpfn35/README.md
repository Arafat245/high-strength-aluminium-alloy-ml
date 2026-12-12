# Cast-alloy property model (TabPFN-3.5)

Code, input data and saved outputs for the cast Al-alloy property model.

## Files
- `allcast_dataset_v12.csv`: training dataset (1025 records).
- `allcast_dataset_frozen_r2.csv`: reference cohort used to define the time-split external test set.
- `allcast_nested.py`: feature construction.
- `bakeoff_prep.py`: builds feature tables (`results_bakeoff_v12/design_*.csv`) and external train/test splits.
- `bakeoff_common.py`: leave-one-study-out folds and fold-wise imputation.
- `bakeoff_run.py`: model training and prediction (`MODEL=TABPFN35`).
- `bakeoff_eval.py`: metrics and study-cluster bootstrap confidence intervals.
- `tabpfn35_candidates.py`: property predictions for the candidate alloys.

## Outputs
- `results_bakeoff_v12/oof_*.csv`, `ext_*.csv`: held-out and external-test predictions of all compared models.
- `results_bakeoff_v12/oof_TABPFN35.csv`: leave-one-study-out held-out predictions.
- `results_bakeoff_v12/ext_TABPFN35.csv`: external-test predictions.
- `results_bakeoff_v12/bakeoff_metrics.csv`, `paper_table_5models*.csv`: performance metrics.
- `results_tabpfn35_candidates/`: candidate property predictions.

## Usage
```
python3 bakeoff_prep.py allcast_dataset_v12.csv results_bakeoff_v12
TABPFN_TOKEN=<token> python3 bakeoff_run.py TABPFN35 results_bakeoff_v12
python3 bakeoff_eval.py results_bakeoff_v12
TABPFN_TOKEN=<token> python3 tabpfn35_candidates.py
```
TabPFN-3.5 requires a Prior Labs API token.
