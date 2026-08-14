### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Run the Full ML Pipeline
Execute the end-to-end master pipeline:
```bash
python run_pipeline.py
```
This script will:
1. Clean raw data and fix negative weight entry errors.
2. Build 44 leakage-free features on the Out-Of-Time (OOT) temporal split.
3. Train baseline and tree models, outputting a model benchmark comparison table.
4. Fit the top Weighted Ensemble model on the full 48,000 training dataset.
5. Populate `validation_predictions.csv` (12,000 rows) and `december-chart-inputs.csv` (31 rows).
6. Automatically run `score.py` verification.

### 3. Run the Scorer Manually
```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Outputs will be saved in `scorer_results/candidate_december.png`.
