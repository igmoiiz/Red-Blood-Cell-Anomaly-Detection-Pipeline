import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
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
    
    X_test = splits["X_test"]
    feature_names = meta["feature_cols"]
    X_test_df = pd.DataFrame(X_test, columns=feature_names) # type: ignore
    
    disease_labels = None
    if "disease_map_inv" in meta:
        disease_labels = [meta["disease_map_inv"][i] for i in range(len(meta["disease_map"]))]

    # ── Binary Anomaly Model ────────────────────────────────────
    model_path = SAVED_DIR / "anomaly_model.json"
    if model_path.exists():
        subsection("SHAP: Anomaly Detection (Binary)")
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        print("  ✓ XGBoost Anomaly Model loaded.")
        
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_test_df)
        np.save(RESULTS_DIR / "shap_values_anomaly.npy", shap_values.values)
        
        # Binary Plots
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test_df, plot_type="bar", show=False)
        plt.title("SHAP Feature Importance (Bar) — Anomaly Detection", fontsize=13)
        fig.savefig(PLOTS_DIR / "shap_anomaly_bar.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.plots.beeswarm(shap_values, max_display=20, show=False)
        plt.title("SHAP Beeswarm — Anomaly Detection", fontsize=13)
        fig.savefig(PLOTS_DIR / "shap_anomaly_beeswarm.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        
        # Waterfall Plot for an anomaly
        preds = (model.predict_proba(X_test_df)[:, 1] >= 0.5).astype(int)
        anomaly_idx = np.where(preds == 1)[0]
        if len(anomaly_idx) > 0:
            target_id = anomaly_idx[0]
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(shap_values[target_id], max_display=12, show=False)
            plt.title(f"SHAP Waterfall (Anomaly) - Idx: {target_id}")
            fig.savefig(PLOTS_DIR / "shap_anomaly_waterfall.png", dpi=DPI, bbox_inches="tight")
            plt.close(fig)
            
        print("  ✓ Binary SHAP artifacts saved.")

    # ── Disease Multi-class Model ────────────────────────────────
    disease_model_path = SAVED_DIR / "disease_model.json"
    if disease_model_path.exists():
        subsection("SHAP: Disease Category (Multi-class)")
        d_model = xgb.XGBClassifier()
        d_model.load_model(disease_model_path)
        print("  ✓ XGBoost Disease Model loaded.")
        
        d_explainer = shap.TreeExplainer(d_model)
        shap_values_d = d_explainer(X_test_df)
        np.save(RESULTS_DIR / "shap_values_disease.npy", shap_values_d.values)
        
        # Multi-class Summary Bar
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values_d.values, X_test_df, plot_type="bar", class_names=disease_labels, show=False)
        plt.title("SHAP Feature Importance — Disease Category", fontsize=13)
        fig.savefig(PLOTS_DIR / "shap_disease_bar.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        print("  ✓ Disease Multi-class SHAP summary saved.")

    # ── Metadata for NLP ─────────────────────────────────────────
    shap_meta = {
        "feature_names": feature_names.tolist() if isinstance(feature_names, np.ndarray) else list(feature_names),
        "disease_labels": disease_labels,
        "is_multiclass": True if disease_model_path.exists() else False
    }
    with open(RESULTS_DIR / "shap_meta.json", "w", encoding="utf-8") as f:
        json.dump(shap_meta, f, indent=4)
        
    print("\n  Stage 4 complete.")

if __name__ == "__main__":
    import sys
    sys.path.append(str(BASE_DIR.parent))
    from main import main as run_preprocess
    
    _, splits, meta = run_preprocess()
    run_shap_analysis(splits, meta)
