# RBC Anomaly Detection — Project Structure

```
rbc_anomaly_detection/
│
├── data/
│   ├── blood_cell_anomaly_detection.csv      ← main dataset (place here)
│   ├── cell_type_reference.csv               ← aux reference
│   ├── cytodiffusion_benchmark_scores.csv    ← benchmark scores
│   └── blood_cell_anomaly_clean.csv          ← generated after EDA
│
├── eda/
│   ├── eda.py                                ← Stage 1: EDA script
│   └── plots/
│       ├── 01_distributions/
│       │   ├── numerical_histograms_raw.png
│       │   ├── morphological_kde_by_anomaly.png
│       │   └── categorical_distributions.png
│       ├── 02_correlation/
│       │   ├── correlation_heatmap_full.png
│       │   ├── correlation_heatmap_morphological.png
│       │   └── feature_target_correlation.png
│       ├── 03_class_analysis/
│       │   ├── class_distributions.png
│       │   ├── anomaly_by_disease_category.png
│       │   └── anomaly_rate_per_cell_type.png
│       ├── 04_outlier_analysis/
│       │   ├── morphological_boxplots_pre_removal.png
│       │   ├── iqr_outlier_counts_pre_removal.png
│       │   └── zscore_top5_pre_removal.png
│       ├── 05_feature_relationships/
│       │   ├── pairplot_morphological_pre_removal.png
│       │   ├── violin_morphological_by_disease_pre_removal.png
│       │   └── scatter_circularity_eccentricity_pre_removal.png
│       ├── 06_post_outlier_removal/
│       │   ├── morphological_boxplots_post_removal.png
│       │   ├── iqr_outlier_counts_post_removal.png
│       │   ├── zscore_top5_post_removal.png
│       │   ├── pairplot_morphological_post_removal.png
│       │   ├── violin_morphological_by_disease_post_removal.png
│       │   └── scatter_circularity_eccentricity_post_removal.png
│       └── 07_clinical_features/
│           ├── clinical_by_disease_boxplot.png
│           ├── clinical_by_anomaly_violin.png
│           ├── rgb_stain_by_anomaly.png
│           └── patient_demographics.png
│
├── models/                                   ← Stage 2-3: trained models (coming)
├── api/                                      ← Stage 5: FastAPI (coming)
├── frontend/                                 ← Stage 5: Next.js (coming)
│
└── requirements.txt
```

## Setup

```bash
# 1. Activate your venv
source venv/Scripts/activate     # Windows
source venv/bin/activate          # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place datasets in data/ folder

# 4. Run EDA
python eda/eda.py
```

## Pipeline Stages

| Stage | Script | Status |
|-------|--------|--------|
| 1 — EDA | `eda/eda.py` | Ready |
| 2 — Binary Classification (XGBoost) | `models/train_anomaly.py` | Next |
| 3 — SHAP Analysis | `models/shap_analysis.py` | Next |
| 4 — Disease Classification | `models/train_disease.py` | Next |
| 5 — NLP Report Generator | `models/nlp_report.py` | Next |
| 6 — FastAPI | `api/main.py` | Next |
| 7 — Next.js Frontend | `frontend/` | Next |
