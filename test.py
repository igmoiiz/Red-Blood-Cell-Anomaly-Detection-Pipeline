import json
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG & PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
SAVED_DIR = BASE_DIR / "models" / "saved"
RESULTS_DIR = BASE_DIR / "models" / "results"

# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED INFERENCE ENGINE
# ─────────────────────────────────────────────────────────────────────────────
class RBCInferenceEngine:
    def __init__(self):
        print("\n[System] Initializing RBC Diagnostic Engine...")
        
        # 1. Load Metadata
        meta_path = SAVED_DIR / "pipeline_meta.joblib"
        if not meta_path.exists():
            raise FileNotFoundError("Pipeline metadata missing. Please run preprocessing first.")
        self.meta = joblib.load(meta_path)
        
        # 2. Load Models
        self.anomaly_model = xgb.XGBClassifier()
        self.anomaly_model.load_model(SAVED_DIR / "anomaly_model.json")
        
        self.disease_model = xgb.XGBClassifier()
        self.disease_model.load_model(SAVED_DIR / "disease_model.json")
        
        # 3. Load Threshold
        try:
            with open(RESULTS_DIR / "anomaly_results.json", "r") as f:
                self.threshold = json.load(f).get("best_threshold", 0.5)
        except:
            self.threshold = 0.5
            
        print(f"  [v] Binary Anomaly Model Loaded (Operational Threshold: {self.threshold:.2f})")
        print(f"  [v] Multi-class Disease Model Loaded (8 Categories)")
        print("  [v] Preprocessor Pipeline Synced.\n")

    def run_inference(self, raw_data: list):
        df = pd.DataFrame(raw_data)
        
        # Internal Mappings
        if "cell_type" in df.columns:
            df["cell_type_enc"] = df["cell_type"].map(self.meta["cell_map"]).fillna(0).astype(int)
            
        drop_cols = ["cell_id", "cell_type", "anomaly_label", "disease_category"]
        X_features = df.drop(columns=[c for c in drop_cols if c in df.columns])
        
        # Preprocessing
        X_processed = self.meta["preprocessor"].transform(X_features)
        X_df = pd.DataFrame(X_processed, columns=self.meta["feature_cols"])
        
        # Predictions
        a_probs = self.anomaly_model.predict_proba(X_df)[:, 1]
        a_preds = (a_probs >= self.threshold).astype(int)
        
        d_probs = self.disease_model.predict_proba(X_df)
        d_preds = np.argmax(d_probs, axis=1)
        
        outputs = []
        for i in range(len(df)):
            disease_name = self.meta["disease_map_inv"][d_preds[i]]
            outputs.append({
                "is_anomalous": bool(a_preds[i]),
                "anomaly_score": float(a_probs[i]),
                "disease_category": disease_name,
                "disease_confidence": float(np.max(d_probs[i])),
                "features": X_features.iloc[i].to_dict()
            })
        return outputs

# ─────────────────────────────────────────────────────────────────────────────
# MOCK DATA GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
def get_mock_payloads():
    return [{
    "patient_age_group": "Adult", "patient_sex": "F", "dataset_source": "HybridLab",
    "staining_protocol": "Giemsa", "microscope_model": "Leica_DM3000", "cell_type": "Ambiguous_RBC",
    
    # Clinical (conflicting anemia signals)
    "wbc_count_per_ul": 9800,
    "rbc_count_millions_per_ul": 3.9,
    "hemoglobin_g_dl": 10.8,
    "hematocrit_pct": 33.5,
    "platelet_count_per_ul": 410000,
    "mcv_fl": 79.5,          # borderline microcytic
    "mchc_g_dl": 31.2,       # slightly low
    
    # Morphological (conflicting geometry)
    "cell_diameter_um": 7.8,
    "nucleus_area_pct": 0.0,
    "chromatin_density": 0.0,
    "cytoplasm_ratio": 1.0,
    "circularity": 0.72,     # not normal, not extreme
    "eccentricity": 0.48,    # moderate elongation
    "granularity_score": 0.22,
    "lobularity_score": 0.0,
    "membrane_smoothness": 0.62,  # irregular but not severe
    
    # Image Pixels (noisy signal)
    "cell_area_px": 3950,
    "perimeter_px": 365,
    "mean_r": 162,
    "mean_g": 82,
    "mean_b": 88,
    "stain_intensity": 112,
    
    # Model signals (uncertain prediction)
    "cytodiffusion_anomaly_score": 0.58,
    "cytodiffusion_classification_confidence": 0.61,
    "labeller_confidence_score": 0.72,
    
    "magnification_x": 1000,
    "image_resolution_px": 1024
}
    ]

# ─────────────────────────────────────────────────────────────────────────────
# MANUAL INPUT HELPER
# ─────────────────────────────────────────────────────────────────────────────
def get_user_input():
    print("\n--- Manual Cell Data Entry ---")
    data = {
        "patient_age_group": input("Patient Age Group (Adult/Child/Elderly) [Adult]: ") or "Adult",
        "patient_sex": input("Patient Sex (M/F) [M]: ") or "M",
        "cell_type": input("Known Cell Type (Optional) [Normal_RBC]: ") or "Normal_RBC",
        "circularity": float(input("Circularity (0.0 to 1.0) [0.9]: ") or 0.9),
        "eccentricity": float(input("Eccentricity (0.0 to 1.0) [0.1]: ") or 0.1),
        "cell_diameter_um": float(input("Cell Diameter (um) [7.5]: ") or 7.5),
        "membrane_smoothness": float(input("Membrane Smoothness (0.0 to 1.0) [0.95]: ") or 0.95),
        "cytodiffusion_anomaly_score": float(input("Legacy Anomaly Score (0.0 to 1.0) [0.1]: ") or 0.1),
    }
    
    # Fill remaining required fields with sensible defaults
    defaults = {
        "dataset_source": "External", "staining_protocol": "Wright", "microscope_model": "Generic",
        "wbc_count_per_ul": 7500, "rbc_count_millions_per_ul": 4.5, "hemoglobin_g_dl": 13.5,
        "hematocrit_pct": 40.0, "platelet_count_per_ul": 250000, "mcv_fl": 88.0, "mchc_g_dl": 33.0,
        "nucleus_area_pct": 0, "chromatin_density": 0, "cytoplasm_ratio": 1, "granularity_score": 0.05,
        "lobularity_score": 0, "cell_area_px": 4000, "perimeter_px": 300, "mean_r": 170, "mean_g": 85, "mean_b": 90,
        "stain_intensity": 115, "cytodiffusion_classification_confidence": 0.9,
        "labeller_confidence_score": 0.9, "magnification_x": 1000, "image_resolution_px": 1024
    }
    for k, v in defaults.items():
        if k not in data: data[k] = v
        
    return [data]

# ─────────────────────────────────────────────────────────────────────────────
# MAIN UI LOOP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    try:
        engine = RBCInferenceEngine()
    except Exception as e:
        print(f"ERROR: {e}")
        return

    while True:
        print("\n" + "═"*50)
        print(" RBC ANOMALY DETECTION - GLOBAL TEST SUITE")
        print("═"*50)
        print("1. Run Batch Test (Mock Production Payloads)")
        print("2. Run Manual Input Prediction")
        print("3. Exit")
        
        choice = input("\nSelect Option (1-3): ")
        
        if choice == '1':
            payloads = get_mock_payloads()
        elif choice == '2':
            payloads = get_user_input()
        elif choice == '3':
            print("Exiting...")
            break
        else:
            print("Invalid choice.")
            continue
            
        # Run Inference
        results = engine.run_inference(payloads)
        
        # Display Results
        for i, res in enumerate(results):
            status = "ANOMALY" if res['is_anomalous'] else "NORMAL"
            print(f"\n[Detection Result - Sample {i+1}]")
            print(f"  Morphology Info : Circular={res['features']['circularity']:.3f} | Eccentric={res['features']['eccentricity']:.3f}")
            print(f"  Binary Status   : << {status} >> (Confidence: {res['anomaly_score']:.4f})")
            print(f"  Disease Group   : << {res['disease_category']} >> (Confidence: {res['disease_confidence']:.4f})")
            
            # NLP Smart Report Generation
            print(f"\n  [Clinical Narrative]")
            from models.nlp_report import generate_template_report, generate_ollama_report, generate_llm_report
            
            # Simulated dummy SHAP for demo purpose in test script
            dummy_shap = {"circularity": -0.4, "eccentricity": 0.6, "anomaly_score": 0.8}
            preds_nlp = {"is_anomalous": res['is_anomalous'], "confidence": res['anomaly_score'], "disease_category": res['disease_category']}
            
            # Try Ollama (since we verified the user has it)
            content = generate_ollama_report(res['features'], dummy_shap, preds_nlp)
            method = "OLLAMA (qwen2.5:7b)"
            
            if not content:
                # Try llama-cpp-python if available
                llm_path = "models/qwen2.5-7b-instruct-q4_k_m.gguf"
                if os.path.exists(llm_path):
                    content = generate_llm_report(llm_path, res['features'], dummy_shap, preds_nlp)
                    method = "LLAMA-CPP"
                else:
                    content = generate_template_report(res['features'], dummy_shap, preds_nlp)
                    method = "TEMPLATE"
            
            print(f"Gen Method: {method}")
            print("-" * 40)
            print(content)
            print("-" * 40)

if __name__ == "__main__":
    main()
