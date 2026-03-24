import json
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SAVED_DIR = BASE_DIR / "models" / "saved"
RESULTS_DIR = BASE_DIR / "models" / "results"

class AnomalyInferencePipeline:
    def __init__(self):
        print("Initializing Inference Pipeline...")
        
        # 1. Load the Preprocessor & Meta dict
        meta_path = SAVED_DIR / "pipeline_meta.joblib"
        if not meta_path.exists():
            raise FileNotFoundError("pipeline_meta.joblib not found. Run Stage 2 first.")
        self.meta = joblib.load(meta_path)
        self.preprocessor = self.meta["preprocessor"]
        self.cell_map = self.meta["cell_map"]
        self.feature_cols = self.meta["feature_cols"]
        self.numerical_cols = self.meta["numerical_cols"]
        self.nominal_cols = self.meta["nominal_cols"]
        
        # 2. Load Threshold from results
        try:
            with open(RESULTS_DIR / "anomaly_results.json", "r") as f:
                self.threshold = json.load(f).get("best_threshold", 0.5)
        except (FileNotFoundError, json.JSONDecodeError):
            self.threshold = 0.5
            
        print(f"  Loaded optimal operational threshold: {self.threshold:.2f}")
            
        # 3. Load the XGBoost Model
        model_path = SAVED_DIR / "anomaly_model.json"
        if not model_path.exists():
            raise FileNotFoundError("anomaly_model.json not found. Run Stage 3 first.")
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)
        print("  XGBoost Binary Classifier Loaded Successfully!\n")

    def predict(self, raw_data_list: list) -> list:
        # Convert incoming JSON dict to DataFrame
        df = pd.DataFrame(raw_data_list)
        
        # 1. Handle Categorical manual mappings identically to training
        if "cell_type" in df.columns:
            df["cell_type_enc"] = df["cell_type"].map(self.cell_map).fillna(0).astype(int)
            
        # 2. Drop targets or non-feature metadata if passed in the raw payload
        drop_cols = ["cell_id", "cell_type", "anomaly_label", "disease_category"]
        df_features = df.drop(columns=[c for c in drop_cols if c in df.columns])
        
        # 3. Ensure we have all necessary columns and nothing else (order technically handled by ColumnTransformer, but let's be strict)
        missing_cols = [c for c in (self.numerical_cols + self.nominal_cols) if c not in df_features.columns]
        if missing_cols:
            raise ValueError(f"Missing required features in payload: {missing_cols}")
            
        # 4. Transform through the scikit-learn pipeline (applies StandardScaling and OneHotEncoding identically!)
        X_processed = self.preprocessor.transform(df_features)
        
        # XGBoost requires Pandas DataFrame or explicit matching when training was Pandas
        X_processed_df = pd.DataFrame(X_processed, columns=self.feature_cols)
        
        # 5. Predict
        probs = self.model.predict_proba(X_processed_df)[:, 1]
        preds = (probs >= self.threshold).astype(int)
        
        results = []
        for i, (prob, pred) in enumerate(zip(probs, preds)):
            results.append({
                "confidence_score" : float(prob),
                "is_anomalous"     : bool(pred),
                "status_text"      : "ANOMALY" if pred else "NORMAL"
            })
            
        return results

# ─────────────────────────────────────────────
# MOCK REAL-WORLD TESTING DATA
# ─────────────────────────────────────────────

def test_live_inference():
    # We are simulating raw JSON payloads hitting the backend API
    # I am fabricating a Normal cell profile and a highly deformed (Anomaly) cell profile
    
    mock_payloads = [
        {
            "patient_age_group": "Adult", "patient_sex": "M", "dataset_source": "Raabin_WBC",
            "staining_protocol": "Wright", "microscope_model": "Olympus_BX51", "cell_type": "Normal_RBC",
            # Clinical
            "wbc_count_per_ul": 6000, "rbc_count_millions_per_ul": 4.8, "hemoglobin_g_dl": 14.5,
            "hematocrit_pct": 43.0, "platelet_count_per_ul": 250000, "mcv_fl": 90.0, "mchc_g_dl": 34.0,
            # Morphological (Normal geometry)
            "cell_diameter_um": 7.5, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
            "cytoplasm_ratio": 1.0, "circularity": 0.95, "eccentricity": 0.1,
            "granularity_score": 0.05, "lobularity_score": 0.0, "membrane_smoothness": 0.98,
            # Image Pixels
            "cell_area_px": 4500, "perimeter_px": 280, "mean_r": 180, "mean_g": 90, "mean_b": 95,
            "stain_intensity": 120, "cytodiffusion_anomaly_score": 0.05, 
            "cytodiffusion_classification_confidence": 0.98, "labeller_confidence_score": 0.99,
            "magnification_x": 1000, "image_resolution_px": 1024
        },
        {
            "patient_age_group": "Elderly", "patient_sex": "F", "dataset_source": "CytoData",
            "staining_protocol": "Giemsa", "microscope_model": "Leica_DM2000", "cell_type": "Sickle_Cell",
            # Clinical (Anemic signals)
            "wbc_count_per_ul": 12000, "rbc_count_millions_per_ul": 2.5, "hemoglobin_g_dl": 7.5,
            "hematocrit_pct": 23.0, "platelet_count_per_ul": 450000, "mcv_fl": 85.0, "mchc_g_dl": 30.0,
            # Morphological (Sickle geometry: long, thin, irregular)
            "cell_diameter_um": 12.5, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
            "cytoplasm_ratio": 1.0, "circularity": 0.25, "eccentricity": 0.85,
            "granularity_score": 0.40, "lobularity_score": 0.0, "membrane_smoothness": 0.30,
            # Image Pixels
            "cell_area_px": 2500, "perimeter_px": 480, "mean_r": 140, "mean_g": 70, "mean_b": 80,
            "stain_intensity": 105, "cytodiffusion_anomaly_score": 0.85, 
            "cytodiffusion_classification_confidence": 0.90, "labeller_confidence_score": 1.0,
            "magnification_x": 1000, "image_resolution_px": 1024
        }
    ]

    print("════════════════════════════════════════════")
    print(" LIVE PREDICTION TEST (MOCK API PAYLOADS)")
    print("════════════════════════════════════════════")

    # Initialize the Pipeline Object
    pipeline = AnomalyInferencePipeline()
    
    # Process
    print("Running Inference over JSON dict entries...")
    results = pipeline.predict(mock_payloads)
    
    # Output perfectly structured results
    for idx, (payload, result) in enumerate(zip(mock_payloads, results)):
        print(f"\n[Test Cell {idx + 1}]")
        print(f"  Input Morphology : Circular={payload['circularity']} | Eccentric={payload['eccentricity']}")
        print(f"  System Diagnosis : << {result['status_text']} >>")
        print(f"  Confidence       : {result['confidence_score']:.4f}")
        
if __name__ == "__main__":
    test_live_inference()
