import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
import xgboost as xgb
import joblib
import requests

# Optional LLM integration
try:
    from llama_cpp import Llama
    HAS_LLAMA = True
except ImportError:
    HAS_LLAMA = False

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
SAVED_DIR = BASE_DIR / "saved"

def section(title: str) -> None:
    print(f"\n{'═'*60}\n  {title}\n{'═'*60}")

def generate_template_report(features, shap_data, predictions):
    """Fallback generator using rule-based templates."""
    report = "MEDICAL DIAGNOSTIC REPORT (AUTOMATED TEMPLATE)\n"
    report += "═" * 45 + "\n\n"
    
    # Anomaly Status
    is_anomaly = predictions.get("is_anomalous", False)
    status = "ANOMALOUS" if is_anomaly else "NORMAL"
    report += f"Clinical Status: {status}\n"
    report += f"Confidence Score: {predictions.get('confidence', 0.0):.4f}\n"
    
    if is_anomaly:
        disease = predictions.get("disease_category", "Unknown")
        report += f"Primary Diagnostic Category: {disease}\n"
        
    report += "\n[Morphological Analysis]\n"
    # Select key morphological features
    key_features = ["circularity", "eccentricity", "cell_diameter_um", "membrane_smoothness"]
    for k in key_features:
        if k in features:
            report += f"- {k.replace('_', ' ').title()}: {features[k]:.4f}\n"
            
    report += "\n[Interpretability - Top Contributing Factors]\n"
    # Use SHAP to find top 3 positive contributors for the prediction
    if shap_data:
        sorted_shap = sorted(shap_data.items(), key=lambda x: abs(x[1]), reverse=True)
        for i, (feat, val) in enumerate(sorted_shap[:3]):
            impact = "increased" if val > 0 else "decreased"
            report += f"{i+1}. {feat} {impact} the diagnostic confidence.\n"
            
    report += "\n[Conclusion]\n"
    if is_anomaly:
        report += "The cell exhibits significant structural deviations. Further clinical review is recommended."
    else:
        report += "The cell morphology appears within normal biological parameters."
        
    return report

def generate_ollama_report(features, shap_data, predictions):
    """Generates report using local Ollama API."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "qwen2.5:7b",
        "prompt": f"You are a professional hematopathologist. Generate a clinical paragraph describing a Red Blood Cell based on these results: Status: {'Anomaly' if predictions['is_anomalous'] else 'Normal'}, Category: {predictions.get('disease_category', 'N/A')}, Features: {json.dumps(features)}, Top Factors: {json.dumps(shap_data)}. Be concise and professional.",
        "stream": False
    }
    try:
        response = requests.post(url, json=payload, timeout=30)
        if response.status_code == 200:
            return response.json().get("response", "").strip()
    except Exception:
        return None
    return None

def generate_llm_report(model_path, features, shap_data, predictions):
    """Generates a rich clinical paragraph using a local LLM."""
    if not HAS_LLAMA:
        return "LLM library not found. Falling back to template."
        
    if not os.path.exists(model_path):
        return f"Model file not found at {model_path}. Falling back to template."

    try:
        llm = Llama(model_path=model_path, n_ctx=2048, verbose=False)
        
        # Build prompt
        prompt = f"""[INST] You are a professional hematopathologist. Generate a clinical paragraph describing a Red Blood Cell based on the following AI analysis data. 
        Focus on flow and professional medical terminology.

        DATA:
        - Diagnostic Status: {'Anomaly' if predictions['is_anomalous'] else 'Normal'}
        - Specific Category: {predictions.get('disease_category', 'N/A')}
        - Key Features: {json.dumps(features, indent=2)}
        - Top SHAP Contributions: {json.dumps(shap_data, indent=2)}

        The report should be concise, paragraph-style, and avoid raw JSON references. [/INST]"""
        
        output = llm(prompt, max_tokens=256, stop=["[/INST]", "</s>"], echo=False)
        return output["choices"][0]["text"].strip() # type: ignore
    except Exception as e:
        return f"LLM Error: {str(e)}. Falling back to template."

def run_nlp_report(splits: dict, meta: dict):
    section("STAGE 6 — NLP Report Generator")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Models for Prediction
    anomaly_model = xgb.XGBClassifier()
    anomaly_model.load_model(SAVED_DIR / "anomaly_model.json")
    
    disease_model = xgb.XGBClassifier()
    disease_model.load_model(SAVED_DIR / "disease_model.json")
    
    # 2. Load SHAP Meta
    try:
        with open(RESULTS_DIR / "shap_meta.json", "r") as f:
            shap_meta = json.load(f)
        shap_values_anomaly = np.load(RESULTS_DIR / "shap_values_anomaly.npy")
        shap_values_disease = np.load(RESULTS_DIR / "shap_values_disease.npy")
    except FileNotFoundError:
        print("  ⚠️ SHAP artifacts not found. NLP reports will lack interpretability context.")
        shap_meta = None
        shap_values_anomaly = None
        shap_values_disease = None

    # 3. Generate Reports for 3 specific samples: 1 Normal, 1 Sickle, 1 Random Anomaly
    X_test = splits["X_test"]
    ya_test = splits["ya_test"]
    yd_test = splits["yd_test"]
    feature_names = meta["feature_cols"]
    disease_labels = [meta["disease_map_inv"][i] for i in range(len(meta["disease_map"]))]
    
    # Get predictions
    X_test_df = pd.DataFrame(X_test, columns=feature_names) # type: ignore
    a_probs = anomaly_model.predict_proba(X_test_df)[:, 1]
    a_preds = (a_probs >= 0.5).astype(int)
    d_preds = disease_model.predict(X_test_df)
    
    # Selection logic
    normal_idx = np.where(a_preds == 0)[0][0]
    sickle_idx = [i for i, v in enumerate(d_preds) if disease_labels[v] == "Sickle_Cell_Anemia"]
    sickle_idx = sickle_idx[0] if sickle_idx else np.where(a_preds == 1)[0][0]
    random_anom = np.where(a_preds == 1)[0][-1]
    
    targets = [
        ("Normal_Cell", normal_idx),
        ("Sickle_Cell", sickle_idx),
        ("Anomaly_Sample", random_anom)
    ]
    
    # LLM Path check
    llm_path = os.getenv("LLM_MODEL_PATH", "models/qwen2.5-7b-instruct-q4_k_m.gguf")
    
    for name, idx in targets:
        # Prepare individual data context
        feat_dict = X_test_df.iloc[idx].to_dict()
        
        s_dict = {}
        if shap_values_anomaly is not None:
            # Get top 5 SHAP binary contributors
            s_vals = shap_values_anomaly[idx]
            top_ids = np.argsort(np.abs(s_vals))[-5:]
            for tid in top_ids:
                s_dict[feature_names[tid]] = float(s_vals[tid])
                
        preds = {
            "is_anomalous": bool(a_preds[idx]),
            "confidence": float(a_probs[idx]),
            "disease_category": disease_labels[d_preds[idx]]
        }
        
        print(f"  Generating report for: {name} (Idx: {idx})...")
        
        # Try Ollama First (Modern & Fast)
        ollama_content = generate_ollama_report(feat_dict, s_dict, preds)
        
        if ollama_content:
            content = ollama_content
            method = "OLLAMA (qwen2.5:7b)"
        elif HAS_LLAMA and os.path.exists(llm_path):
            content = generate_llm_report(llm_path, feat_dict, s_dict, preds)
            method = "LLAMA-CPP"
        else:
            content = generate_template_report(feat_dict, s_dict, preds)
            method = "TEMPLATE"
            
        # Save
        report_path = REPORTS_DIR / f"report_{name}.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Generation Method: {method}\n")
            f.write(content)
            
        print(f"  [saved] {report_path}")

    print("\n  Stage 6 complete.")

if __name__ == "__main__":
    import sys
    sys.path.append(str(BASE_DIR.parent))
    from main import main as run_preprocess
    _, splits, meta = run_preprocess()
    run_nlp_report(splits, meta)
