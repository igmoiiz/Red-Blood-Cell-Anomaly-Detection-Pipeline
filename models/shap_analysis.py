import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
import joblib
import json
from pathlib import Path

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR.parent / "plots" / "models" / "shap"
RESULTS_DIR = BASE_DIR / "results"
SAVED_DIR = BASE_DIR / "saved"
DPI = 150

def section(title: str) -> None:
    print(f"\n{'═'*60}\n  {title}\n{'═'*60}")

def subsection(title: str) -> None:
    print(f"\n  {'─'*56}\n  {title}\n  {'─'*56}")

def run_shap_analysis(splits: dict, meta: dict):
    section("STAGE 4 — SHAP Analysis")
    
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load model and test sets
    model_path = SAVED_DIR / "anomaly_model.json"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run Stage 3 first.")
        
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    print("  ✓ XGBoost Model loaded.")
    
    X_test = splits["X_test"]
    ya_test = splits["ya_test"]
    
    feature_names = meta["feature_cols"]
    X_test_df = pd.DataFrame(X_test, columns=feature_names) # type: ignore
    
    subsection("Computing SHAP Values (TreeExplainer)")
    # XGBoost supports fast TreeExplainer natively
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test_df)
    
    print(f"  ✓ SHAP Values computed. Shape: {shap_values.values.shape}")
    
    # Save SHAP values using numpy
    shap_file = RESULTS_DIR / "shap_values.npy"
    np.save(shap_file, shap_values.values)
    print(f"  [saved] models/results/shap_values.npy")
    
    # Extract base_value handling multiple formats
    base_val = explainer.expected_value
    if isinstance(base_val, np.ndarray):
        base_val = float(base_val[0])
    else:
        base_val = float(base_val) # type: ignore
        
    shap_meta = {
        "base_value": base_val,
        "feature_names": feature_names.tolist() if isinstance(feature_names, np.ndarray) else list(feature_names)
    }
    with open(RESULTS_DIR / "shap_meta.json", "w", encoding="utf-8") as f:
        json.dump(shap_meta, f, indent=4)
    print(f"  [saved] models/results/shap_meta.json")
        
    subsection("Global Interpretability Plots")
    
    # Global Summary Bar Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_df, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance (Global Summary)", fontsize=13)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "shap_summary_bar.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] plots/models/shap/shap_summary_bar.png")
    
    # Global Beeswarm Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, max_display=20, show=False)
    plt.title("SHAP Beeswarm Plot (Global Impact)", fontsize=13)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "shap_beeswarm.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] plots/models/shap/shap_beeswarm.png")
    
    subsection("Local Interpretability Plots (Waterfall)")
    
    probs = model.predict_proba(X_test)[:, 1]
    
    try:
        with open(RESULTS_DIR / "anomaly_results.json", "r", encoding="utf-8") as f:
            best_thresh = json.load(f).get("best_threshold", 0.5)
    except FileNotFoundError:
        best_thresh = 0.5
        
    preds = (probs >= best_thresh).astype(int)
    
    correct_normal_idx = np.where((preds == 0) & (ya_test == 0))[0]
    correct_anomaly_idx = np.where((preds == 1) & (ya_test == 1))[0]
    misclassified_idx = np.where(preds != ya_test)[0]
    
    def draw_waterfall(idx_array, name, logic_tag):
        if len(idx_array) == 0:
            print(f"  - No sample found for {name} ({logic_tag}). Skipping pattern.")
            return
            
        target_id = idx_array[0]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(shap_values[target_id], max_display=12, show=False)
        plt.title(f"SHAP Waterfall: {name} (Idx: {target_id})\nActual: {ya_test[target_id]} | Pred: {preds[target_id]} (Prob: {probs[target_id]:.3f})")
        plt.tight_layout()
        fig.savefig(PLOTS_DIR / f"shap_waterfall_{logic_tag}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print(f"  [saved] plots/models/shap/shap_waterfall_{logic_tag}.png")

    draw_waterfall(correct_normal_idx, "Correctly Predicted Normal", "correct_normal")
    draw_waterfall(correct_anomaly_idx, "Correctly Predicted Anomaly", "correct_anomaly")
    draw_waterfall(misclassified_idx, "Misclassified Instance", "misclassified")
    
    subsection("Force Plots (HTML export for 5 random samples)")
    
    rng = np.random.default_rng(42)
    sample_size = min(5, len(X_test_df))
    random_idx = rng.choice(len(X_test_df), size=sample_size, replace=False)
    
    for i, idx in enumerate(random_idx):
        # We output Interactive HTML
        force_plot = shap.plots.force(
            base_val,
            shap_values[idx].values,
            X_test_df.iloc[idx],
            matplotlib=False
        )
        html_path = PLOTS_DIR / f"shap_force_random_{i}_idx_{idx}.html"
        shap.save_html(str(html_path), force_plot) # type: ignore
        print(f"  [saved] plots/models/shap/shap_force_random_{i}_idx_{idx}.html")
        
    print("\n  Stage 4 complete.")

if __name__ == "__main__":
    import sys
    sys.path.append(str(BASE_DIR.parent))
    from main import main as run_preprocess
    
    _, splits, meta = run_preprocess()
    run_shap_analysis(splits, meta)
