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

class DiseaseInferencePipeline:
    def __init__(self):
        print("Initializing Disease Inference Pipeline...")
        self.meta = joblib.load(SAVED_DIR / "pipeline_meta.joblib")
        self.preprocessor = self.meta["preprocessor"]
        self.feature_cols = self.meta["feature_cols"]
        self.disease_map_inv = self.meta["disease_map_inv"]
        
        self.model = xgb.XGBClassifier()
        self.model.load_model(SAVED_DIR / "disease_model.json")
        print("  XGBoost Multi-Class Classifier Loaded Successfully!\n")

    def predict(self, raw_data_list: list) -> list:
        df = pd.DataFrame(raw_data_list)
        if "cell_type" in df.columns:
            df["cell_type_enc"] = df["cell_type"].map(self.meta["cell_map"]).fillna(0).astype(int)
            
        drop_cols = ["cell_id", "cell_type", "anomaly_label", "disease_category"]
        df_features = df.drop(columns=[c for c in drop_cols if c in df.columns])
        
        X_processed = self.preprocessor.transform(df_features)
        X_processed_df = pd.DataFrame(X_processed, columns=self.feature_cols)
        
        probs = self.model.predict_proba(X_processed_df)
        preds = self.model.predict(X_processed_df)
        
        results = []
        for prob, pred in zip(probs, preds):
            results.append({
                "confidence_score" : float(np.max(prob)),
                "disease_class"    : self.disease_map_inv[pred]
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
        "patient_age_group": "Adult", "patient_sex": "F", "dataset_source": "Raabin_WBC",
        "staining_protocol": "Wright", "microscope_model": "Olympus_BX53", "cell_type": "Microcytic_RBC",
        "wbc_count_per_ul": 7000, "rbc_count_millions_per_ul": 3.2, "hemoglobin_g_dl": 9.0,
        "hematocrit_pct": 30.0, "platelet_count_per_ul": 300000, "mcv_fl": 65.0, "mchc_g_dl": 28.0,
        "cell_diameter_um": 5.5, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.88, "eccentricity": 0.2,
        "granularity_score": 0.08, "lobularity_score": 0.0, "membrane_smoothness": 0.92,
        "cell_area_px": 3000, "perimeter_px": 240, "mean_r": 170, "mean_g": 85, "mean_b": 90,
        "stain_intensity": 115, "cytodiffusion_anomaly_score": 0.4,
        "cytodiffusion_classification_confidence": 0.85, "labeller_confidence_score": 0.95,
        "magnification_x": 1000, "image_resolution_px": 1024
    },
    {
        "patient_age_group": "Child", "patient_sex": "M", "dataset_source": "CytoData",
        "staining_protocol": "Giemsa", "microscope_model": "Leica_DM3000", "cell_type": "Macrocytic_RBC",
        "wbc_count_per_ul": 8000, "rbc_count_millions_per_ul": 3.0, "hemoglobin_g_dl": 10.5,
        "hematocrit_pct": 35.0, "platelet_count_per_ul": 280000, "mcv_fl": 110.0, "mchc_g_dl": 33.0,
        "cell_diameter_um": 10.5, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.90, "eccentricity": 0.15,
        "granularity_score": 0.07, "lobularity_score": 0.0, "membrane_smoothness": 0.94,
        "cell_area_px": 6000, "perimeter_px": 350, "mean_r": 185, "mean_g": 95, "mean_b": 100,
        "stain_intensity": 130, "cytodiffusion_anomaly_score": 0.35,
        "cytodiffusion_classification_confidence": 0.88, "labeller_confidence_score": 0.96,
        "magnification_x": 1000, "image_resolution_px": 1024
    },
    {
        "patient_age_group": "Adult", "patient_sex": "M", "dataset_source": "Raabin_WBC",
        "staining_protocol": "Wright", "microscope_model": "Olympus_CX23", "cell_type": "Spherocyte",
        "wbc_count_per_ul": 7500, "rbc_count_millions_per_ul": 4.0, "hemoglobin_g_dl": 12.0,
        "hematocrit_pct": 36.0, "platelet_count_per_ul": 260000, "mcv_fl": 80.0, "mchc_g_dl": 37.0,
        "cell_diameter_um": 6.5, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.99, "eccentricity": 0.02,
        "granularity_score": 0.06, "lobularity_score": 0.0, "membrane_smoothness": 0.97,
        "cell_area_px": 4200, "perimeter_px": 260, "mean_r": 175, "mean_g": 88, "mean_b": 92,
        "stain_intensity": 125, "cytodiffusion_anomaly_score": 0.5,
        "cytodiffusion_classification_confidence": 0.87, "labeller_confidence_score": 0.94,
        "magnification_x": 1000, "image_resolution_px": 1024
    },
    {
        "patient_age_group": "Elderly", "patient_sex": "F", "dataset_source": "CytoData",
        "staining_protocol": "Giemsa", "microscope_model": "Leica_DM500", "cell_type": "Elliptocyte",
        "wbc_count_per_ul": 9000, "rbc_count_millions_per_ul": 3.8, "hemoglobin_g_dl": 11.0,
        "hematocrit_pct": 34.0, "platelet_count_per_ul": 310000, "mcv_fl": 82.0, "mchc_g_dl": 32.0,
        "cell_diameter_um": 9.0, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.55, "eccentricity": 0.7,
        "granularity_score": 0.1, "lobularity_score": 0.0, "membrane_smoothness": 0.8,
        "cell_area_px": 5000, "perimeter_px": 420, "mean_r": 165, "mean_g": 80, "mean_b": 85,
        "stain_intensity": 118, "cytodiffusion_anomaly_score": 0.6,
        "cytodiffusion_classification_confidence": 0.82, "labeller_confidence_score": 0.92,
        "magnification_x": 1000, "image_resolution_px": 1024
    },
    {
        "patient_age_group": "Adult", "patient_sex": "M", "dataset_source": "Raabin_WBC",
        "staining_protocol": "Wright", "microscope_model": "Olympus_BX51", "cell_type": "Target_Cell",
        "wbc_count_per_ul": 8500, "rbc_count_millions_per_ul": 3.5, "hemoglobin_g_dl": 10.0,
        "hematocrit_pct": 32.0, "platelet_count_per_ul": 270000, "mcv_fl": 75.0, "mchc_g_dl": 29.0,
        "cell_diameter_um": 8.0, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.92, "eccentricity": 0.25,
        "granularity_score": 0.15, "lobularity_score": 0.0, "membrane_smoothness": 0.85,
        "cell_area_px": 4700, "perimeter_px": 300, "mean_r": 160, "mean_g": 78, "mean_b": 82,
        "stain_intensity": 110, "cytodiffusion_anomaly_score": 0.55,
        "cytodiffusion_classification_confidence": 0.84, "labeller_confidence_score": 0.93,
        "magnification_x": 1000, "image_resolution_px": 1024
    },
    {
        "patient_age_group": "Child", "patient_sex": "F", "dataset_source": "CytoData",
        "staining_protocol": "Giemsa", "microscope_model": "Leica_DM2000", "cell_type": "Schistocyte",
        "wbc_count_per_ul": 11000, "rbc_count_millions_per_ul": 2.8, "hemoglobin_g_dl": 8.5,
        "hematocrit_pct": 28.0, "platelet_count_per_ul": 400000, "mcv_fl": 78.0, "mchc_g_dl": 31.0,
        "cell_diameter_um": 6.0, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.4, "eccentricity": 0.75,
        "granularity_score": 0.2, "lobularity_score": 0.0, "membrane_smoothness": 0.6,
        "cell_area_px": 2800, "perimeter_px": 460, "mean_r": 150, "mean_g": 75, "mean_b": 78,
        "stain_intensity": 100, "cytodiffusion_anomaly_score": 0.75,
        "cytodiffusion_classification_confidence": 0.9, "labeller_confidence_score": 0.97,
        "magnification_x": 1000, "image_resolution_px": 1024
    },
    {
        "patient_age_group": "Adult", "patient_sex": "F", "dataset_source": "Raabin_WBC",
        "staining_protocol": "Wright", "microscope_model": "Olympus_BX43", "cell_type": "Burr_Cell",
        "wbc_count_per_ul": 9500, "rbc_count_millions_per_ul": 3.6, "hemoglobin_g_dl": 11.2,
        "hematocrit_pct": 34.5, "platelet_count_per_ul": 290000, "mcv_fl": 88.0, "mchc_g_dl": 33.5,
        "cell_diameter_um": 7.2, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.7, "eccentricity": 0.4,
        "granularity_score": 0.3, "lobularity_score": 0.0, "membrane_smoothness": 0.5,
        "cell_area_px": 4100, "perimeter_px": 390, "mean_r": 155, "mean_g": 77, "mean_b": 80,
        "stain_intensity": 112, "cytodiffusion_anomaly_score": 0.65,
        "cytodiffusion_classification_confidence": 0.86, "labeller_confidence_score": 0.95,
        "magnification_x": 1000, "image_resolution_px": 1024
    },
    {
        "patient_age_group": "Elderly", "patient_sex": "M", "dataset_source": "CytoData",
        "staining_protocol": "Giemsa", "microscope_model": "Leica_DM750", "cell_type": "Acanthocyte",
        "wbc_count_per_ul": 10000, "rbc_count_millions_per_ul": 3.3, "hemoglobin_g_dl": 10.8,
        "hematocrit_pct": 33.0, "platelet_count_per_ul": 320000, "mcv_fl": 85.0, "mchc_g_dl": 32.5,
        "cell_diameter_um": 7.8, "nucleus_area_pct": 0.0, "chromatin_density": 0.0,
        "cytoplasm_ratio": 1.0, "circularity": 0.6, "eccentricity": 0.5,
        "granularity_score": 0.35, "lobularity_score": 0.0, "membrane_smoothness": 0.45,
        "cell_area_px": 4300, "perimeter_px": 410, "mean_r": 150, "mean_g": 74, "mean_b": 79,
        "stain_intensity": 108, "cytodiffusion_anomaly_score": 0.7,
        "cytodiffusion_classification_confidence": 0.88, "labeller_confidence_score": 0.96,
        "magnification_x": 1000, "image_resolution_px": 1024
    }
]

    print("════════════════════════════════════════════")
    print(" LIVE PREDICTION TEST (MOCK API PAYLOADS)")
    print("════════════════════════════════════════════")

    # Initialize the Pipeline Object
    pipeline = AnomalyInferencePipeline()
    disease_pipeline = DiseaseInferencePipeline()
    
    # Process
    print("Running Inference over JSON dict entries...")
    results = pipeline.predict(mock_payloads)
    disease_results = disease_pipeline.predict(mock_payloads)
    
    # Output perfectly structured results
    for idx, (payload, result, d_result) in enumerate(zip(mock_payloads, results, disease_results)):
        print(f"\n[Test Cell {idx + 1}]")
        print(f"  Input Morphology : Circular={payload['circularity']} | Eccentric={payload['eccentricity']}")
        print(f"  Binary Diagnosis : << {result['status_text']} >> (Conf: {result['confidence_score']:.4f})")
        print(f"  Disease Category : << {d_result['disease_class']} >> (Conf: {d_result['confidence_score']:.4f})")
        
if __name__ == "__main__":
    test_live_inference()
