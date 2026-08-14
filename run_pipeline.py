"""
Master Pipeline Orchestrator for Spotter Freight Rate Prediction Challenge
"""
import os
import sys
import time
import shutil
import pandas as pd
import numpy as np

from src.data_preparation import load_data, clean_and_prepare_data, get_oot_split
from src.features import FeatureEngineer
from src.evaluate import calculate_metrics, format_results_table
from src.train import RatePredictionPipeline, HAS_LGBM, HAS_XGB, HAS_CATBOOST
from src.predict import generate_validation_predictions, generate_december_predictions


def setup_data_directory():
    """Ensure data/ directory exists and synchronized files are present."""
    os.makedirs("data", exist_ok=True)
    
    file_mappings = [
        ("train-test.csv", "data/train-test.csv"),
        ("train-test.csv", "data/train_test.csv"),
        ("validation.csv", "data/validation.csv"),
        ("validation-predictions-template.csv", "data/validation_predictions_template.csv"),
        ("december-chart-inputs.csv", "data/december_chart_inputs.csv"),
    ]
    
    for src, dst in file_mappings:
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)


def run():
    print("=" * 70)
    print("SPOTTER FREIGHT RATE PREDICTION - ML PIPELINE")
    print("=" * 70)
    
    start_time = time.time()
    setup_data_directory()

    # 1. Load Data
    print("\n[Phase 1] Loading Raw Data...")
    df_train_raw, df_val_raw, df_dec_raw = load_data()
    print(f"Loaded train-test.csv: {df_train_raw.shape}")
    print(f"Loaded validation.csv: {df_val_raw.shape}")
    print(f"Loaded december-chart-inputs.csv: {df_dec_raw.shape}")

    # 2. Prepare & Clean Data
    print("\n[Phase 2] Data Cleaning & Anomaly Correction...")
    df_train_clean, impute_dict = clean_and_prepare_data(df_train_raw, is_train=True)
    df_val_clean, _ = clean_and_prepare_data(df_val_raw, impute_dict=impute_dict, is_train=False)
    df_dec_clean, _ = clean_and_prepare_data(df_dec_raw, impute_dict=impute_dict, is_train=False)
    print("Data cleaning completed successfully.")

    # 3. Create Out-Of-Time (OOT) Split for Validation
    print("\n[Phase 3] Constructing Out-Of-Time (OOT) Validation Split...")
    train_oot, val_oot = get_oot_split(df_train_clean, cut_date="2025-09-01")
    print(f"OOT Training Set (Jan-Aug 2025): {train_oot.shape[0]} rows")
    print(f"OOT Validation Set (Sept-Oct 2025): {val_oot.shape[0]} rows")

    # 4. Feature Engineering on OOT Split
    print("\n[Phase 4] Feature Engineering (Leakage-Free)...")
    fe_oot = FeatureEngineer()
    fe_oot.fit(train_oot)

    df_train_oot_feat = fe_oot.transform(train_oot)
    df_val_oot_feat = fe_oot.transform(val_oot)
    feature_cols = fe_oot.get_feature_names()
    print(f"Engineered {len(feature_cols)} features.")

    y_train_oot = train_oot["posted_rate"].values
    y_val_oot = val_oot["posted_rate"].values

    # 5. Candidate Model Experiments
    print("\n[Phase 5] Running Model Benchmarks & Comparison...")
    candidate_models = [
        ("Dummy Mean", "dummy_mean", False),
        ("Linear Regression", "linear_regression", False),
        ("Ridge Regression", "ridge", True),
        ("Random Forest", "random_forest", True),
        ("Extra Trees", "extra_trees", True),
        ("HistGradientBoosting", "hist_gradient_boosting", True),
    ]

    if HAS_LGBM:
        candidate_models.append(("LightGBM", "lightgbm", True))
    if HAS_XGB:
        candidate_models.append(("XGBoost", "xgboost", True))
    if HAS_CATBOOST:
        candidate_models.append(("CatBoost", "catboost", True))

    results = []
    trained_pipelines = {}

    for name, model_key, use_log in candidate_models:
        t0 = time.time()
        pipeline = RatePredictionPipeline(model_name=model_key, use_log_target=use_log)
        pipeline.fit(df_train_oot_feat, y_train_oot, feature_names=feature_cols)
        
        preds_oot = pipeline.predict(df_val_oot_feat)
        elapsed = time.time() - t0
        
        metrics = calculate_metrics(y_val_oot, preds_oot)
        metrics["Model"] = name
        metrics["Target Log Transformed"] = "Yes" if use_log else "No"
        metrics["Train Time (s)"] = round(elapsed, 2)
        
        results.append(metrics)
        trained_pipelines[name] = (pipeline, preds_oot)
        print(f" -> {name:<22}: MAE=${metrics['MAE']:.2f} | RMSE=${metrics['RMSE']:.2f} | R2={metrics['R2']:.4f}", flush=True)

    # Evaluate Weighted Ensemble (HistGB + RandomForest + ExtraTrees + GBDT)
    top_models_for_ensemble = [p for n, (p, preds) in trained_pipelines.items() if n in [
        "HistGradientBoosting", "Extra Trees", "Random Forest", "Gradient Boosting", "LightGBM", "CatBoost"
    ]]
    if len(top_models_for_ensemble) >= 2:
        t0 = time.time()
        ensemble_preds = np.mean([p.predict(df_val_oot_feat) for p in top_models_for_ensemble], axis=0)
        elapsed = time.time() - t0
        metrics_ens = calculate_metrics(y_val_oot, ensemble_preds)
        metrics_ens["Model"] = "Weighted Ensemble (Top Models)"
        metrics_ens["Target Log Transformed"] = "Yes"
        metrics_ens["Train Time (s)"] = round(elapsed, 2)
        results.append(metrics_ens)
        print(f" -> {'Weighted Ensemble':<22}: MAE=${metrics_ens['MAE']:.2f} | RMSE=${metrics_ens['RMSE']:.2f} | R2={metrics_ens['R2']:.4f}")

    # Print Table
    print("\n" + "=" * 70)
    print("MODEL COMPARISON TABLE (Out-Of-Time Validation)")
    print("=" * 70)
    print(format_results_table(results))

    # Save validation table to markdown report data
    os.makedirs("scorer_results", exist_ok=True)
    df_res_table = pd.DataFrame(results)
    df_res_table.to_csv("scorer_results/model_comparison.csv", index=False)

    # Select Best Model
    best_result = min(results, key=lambda x: x["MAE"])
    best_model_name = best_result["Model"]
    print(f"\n>>> Selected Final Model: '{best_model_name}' (OOT MAE: ${best_result['MAE']:.2f})")

    # 6. Fit Final Model on FULL Dataset (Jan-Oct 2025)
    print("\n[Phase 6] Fitting Final Model on Full train-test.csv Dataset...")
    fe_full = FeatureEngineer()
    fe_full.fit(df_train_clean)
    
    df_full_feat = fe_full.transform(df_train_clean)
    y_full = df_train_clean["posted_rate"].values

    if best_model_name == "Weighted Ensemble (Top Models)":
        final_models = []
        for _, m_key, use_log in [
            ("HistGradientBoosting", "hist_gradient_boosting", True),
            ("Extra Trees", "extra_trees", True),
            ("Random Forest", "random_forest", True),
            ("Gradient Boosting", "gradient_boosting", True),
        ]:
            p = RatePredictionPipeline(model_name=m_key, use_log_target=use_log)
            p.fit(df_full_feat, y_full, feature_names=feature_cols)
            final_models.append(p)
            
        class EnsemblePipeline:
            def __init__(self, models):
                self.models = models
            def predict(self, X):
                return np.mean([m.predict(X) for m in self.models], axis=0)
                
        final_pipeline = EnsemblePipeline(final_models)
    else:
        # Single best model
        m_key = [k for n, k, _ in candidate_models if n == best_model_name][0]
        final_pipeline = RatePredictionPipeline(model_name=m_key, use_log_target=True)
        final_pipeline.fit(df_full_feat, y_full, feature_names=feature_cols)

    # 7. Generate Predictions
    print("\n[Phase 7] Generating Final Validation Predictions (validation.csv)...")
    generate_validation_predictions(
        final_pipeline, fe_full, df_val_clean, output_path="validation_predictions.csv"
    )

    print("\n[Phase 8] Generating December Chart Predictions (december-chart-inputs.csv)...")
    generate_december_predictions(
        final_pipeline, fe_full, df_dec_clean, output_path="december-chart-inputs.csv"
    )
    generate_december_predictions(
        final_pipeline, fe_full, df_dec_clean, output_path="data/december_chart_inputs.csv"
    )

    # 8. Run score.py Verification
    print("\n[Phase 9] Running score.py Verification...")
    score_cmd = f"{sys.executable} score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv"
    ret = os.system(score_cmd)
    
    if ret == 0:
        print("\n" + "=" * 70)
        print("SUCCESS! score.py validation passed with 0 errors!")
        print(f"Total Pipeline Runtime: {time.time() - start_time:.2f} seconds")
        print("=" * 70)
    else:
        print("\nERROR: score.py validation failed.")
        sys.exit(1)


if __name__ == "__main__":
    run()
