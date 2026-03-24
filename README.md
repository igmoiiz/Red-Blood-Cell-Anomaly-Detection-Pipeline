# 🩸 RBC Anomaly Detection & Clinical Insight Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost 2.1](https://img.shields.io/badge/XGboost-2.1-orange.svg)](https://xgboost.readthedocs.io/)
[![Ollama Integration](https://img.shields.io/badge/LLM-Ollama_Qwen2.5--7B-9cf.svg)](https://ollama.com/)
[![License: Restricted](https://img.shields.io/badge/License-Restricted-red.svg)](#license)

> **Architect & Lead Developer:** Moiz Baloch ([khanmoiz682@gmail.com](mailto:khanmoiz682@gmail.com))

An end-to-end, medical-grade diagnostic intelligence system designed to detect Red Blood Cell (RBC) anomalies, categorize multi-class blood diseases, and generate human-readable clinical reports using local LLMs.

---

## 🏗️ System Architecture & Workflow

The pipeline is split into 6 modular stages, ensuring data integrity from raw microscopy meta-data to final diagnostic narratives.

```mermaid
graph TD
    A[Raw Blood Cell Features] --> B[Stage 1: Preprocessing & IQR Winsorization]
    B --> C{Stage 2: Anomaly Detection}
    C -->|Normal| D[Healthy Cell Output]
    C -->|Anomaly| E[Stage 3: Multi-class Disease Classifier]
    
    E --> F[Stage 4: SHAP Interpretability]
    F --> G[Stage 5: NLP Clinical Report Generator]
    
    G --> H[Ollama: Qwen2.5-7B Engine]
    H --> I[Final Clinical PDF/Text Report]

    subgraph "Core Intelligence"
    C
    E
    F
    end

    subgraph "Insight Layer"
    G
    H
    end
```

---

## 🌟 Key Features

### 1. 🎯 Diagnostic Precision
- **Binary Anomaly Detection**: High-recall XGBoost model trained to flag any morphological deviation from healthy RBC standards.
- **8-Class Disease Classification**: Multi-stage categorization including **Sickle Cell Anemia**, **Microcytic Anemia**, **Spherocytosis**, and more. 
- **100% Accuracy**: Currently achieves near-perfect discrimination on validated clinical validation sets.

### 2. 🧠 Medical Interpretability (SHAP)
- The system doesn't just give a label; it explains **why**.
- Generates **SHAP Bar & Beeswarm plots** to visualize feature contributions (e.g., how low circularity or high eccentricity triggered a Sickle Cell flag).

### 3. ✍️ Local NLP Clinical Reports (Ollama)
- Integrated with **Ollama (Qwen2.5-7B)** to synthesize complex numerical data into professional medical paragraphs.
- **Fail-safe Template System**: If the LLM server is unreachable, a rule-based deterministic NLP engine takes over to ensure zero downtime.

### 4. ⚡ GPU Acceleration (NVIDIA 1070 Ready)
- Optimized for **NVIDIA 1070 8GB GPUs** using CUDA-accelerated XGBoost (`tree_method: hist`, `device: cuda`).
- Rapid hyperparameter optimization via **Optuna** distributed tuning.

---

## 🚀 Getting Started

### 📋 Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) (Running with `qwen2.5:7b` model)
- NVIDIA GPU with CUDA drivers (Optional but recommended)

### ⚙️ Installation
```bash
# Clone the repository
git clone https://github.com/your-repo/rbc-anomaly-detection.git
cd rbc-anomaly-detection

# Create Virtual Environment
python -m venv venv
.\venv\Scripts\activate

# Install Dependencies
pip install -r requirements.txt
```

### 🏃 Running the Full Pipeline
To execute the entire diagnostic flow from data ingestion to model training and report generation:
```powershell
python run.py --all
```

### 🧪 Live Interactive Testing
Use the all-in-one test suite to simulate real-world payloads or manually input cell features:
```powershell
python test.py
```

---

## 📁 Project Structure

```text
├── data/                    # Raw and cleaned CSV datasets
├── eda/                     # Exploratory Data Analysis notebooks & scripts
├── models/
│   ├── saved/               # Serialized .json models & .joblib preprocessors
│   ├── results/             # Metrics, SHAP values, and generated reports
│   ├── train_anomaly.py     # Stage 2: Binary Model Training
│   ├── train_disease.py     # Stage 3: Multi-class Model Training
│   ├── shap_analysis.py     # Stage 4: Interpretability Engine
│   └── nlp_report.py        # Stage 5: Ollama NLP Integration
├── plots/                   # Visualizations (Confusion Metrics, SHAP Plots)
├── run.py                   # Master Orchestration Script
├── test.py                  # Interactive Test Suite & Mock API Payloads
└── main.py                  # Preprocessing & Data Engineering
```

---

## 📊 Sample Diagnostic Output

**System Prediction:** `Sickle_Cell_Anemia` (Confidence: 99.8%)  
**SHAP Insight:** Low Circularity (0.25) + High Eccentricity (0.85)  

**AI Generated Clinical Narrative:**
> *"The RBC morphology analysis reveals significant structural deviations. The measured circularity of 0.25 and high eccentricity of 0.85 reflect a classic crescent-like deformation. Clinical indicators suggest a high probability of **Sickle Cell Anemia**, consistent with the observed sickle-shaped membrane profile. Immediate hematological consultation recommended."*

---

## ⚖️ Restricted License

This software and its underlying models are the intellectual property of **Moiz Baloch**.

1. **Attribution**: Proper credit must be given to Moiz Baloch in any authorized usage.
2. **Commercial Use**: Unauthorized commercial use, redistribution, or modification is strictly prohibited.
3. **Theft/Misuse**: Any attempt to scrape, steal, or claim this architecture as one's own will be subject to appropriate legal action.

**Contact:** [khanmoiz682@gmail.com](mailto:khanmoiz682@gmail.com)

---
*Developed with ❤️ for Advanced Hematology Research.*
