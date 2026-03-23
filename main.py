"""
RBC Anomaly Detection — Main Pipeline
======================================
Entry point for the full ML pipeline.

Stages:
  1. Load & describe dataset
  2. Preprocessing (encoding, scaling, train/val/test split)
  3. XGBoost — binary anomaly classification
  4. SHAP analysis
  5. XGBoost — disease category classification
  6. NLP report generation
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
CLEAN_CSV   = DATASET_DIR / "blood_cell_anomaly_clean.csv"

RANDOM_SEED = 42
TEST_SIZE   = 0.15
VAL_SIZE    = 0.15   # fraction of remaining after test split

# Features used for modelling
DROP_COLS = [
    "cell_id",            # identifier — no predictive value
    "anomaly_label",      # target 1
    "disease_category",   # target 2 (also used as feature in some stages)
    "cell_type",          # high-cardinality label — encoded separately
]

CATEGORICAL_ENCODE = [
    "patient_age_group",
    "patient_sex",
    "dataset_source",
    "staining_protocol",
    "microscope_model",
]

np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def section(title: str) -> None:
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def subsection(title: str) -> None:
    print(f"\n  {'─'*56}")
    print(f"  {title}")
    print(f"  {'─'*56}")


# ─────────────────────────────────────────────
# STAGE 1 — LOAD & DESCRIBE
# ─────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    section("STAGE 1 — Load & Describe Dataset")

    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            f"Clean dataset not found at {CLEAN_CSV}\n"
            "Run eda/eda.py first to generate it."
        )

    df = pd.read_csv(CLEAN_CSV)

    # ── Basic info ──────────────────────────────
    subsection("Basic Info")
    print(f"  Rows        : {df.shape[0]:,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Memory      : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    print(f"  Missing vals: {df.isnull().sum().sum()}")

    # ── Column types ────────────────────────────
    subsection("Column Types")
    numerical   = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical = df.select_dtypes(include=["object"]).columns.tolist()
    print(f"  Numerical   ({len(numerical)}) : {numerical}")
    print(f"  Categorical ({len(categorical)}) : {categorical}")

    # ── Target distribution ──────────────────────
    subsection("Target 1 — anomaly_label")
    vc = df["anomaly_label"].value_counts()
    total = len(df)
    print(f"  Normal  (0) : {vc[0]:,}  ({vc[0]/total*100:.1f}%)")
    print(f"  Anomaly (1) : {vc[1]:,}  ({vc[1]/total*100:.1f}%)")
    print(f"  Imbalance   : {vc[0]/vc[1]:.2f}:1")
    print(f"  scale_pos_weight (XGBoost) : {vc[0]/vc[1]:.4f}")

    subsection("Target 2 — disease_category")
    dc = df["disease_category"].value_counts()
    for cat, count in dc.items():
        print(f"  {cat:<25} : {count:>5,}  ({count/total*100:.1f}%)")

    subsection("Target 3 — cell_type (19 classes)")
    ct = df["cell_type"].value_counts()
    for ctype, count in ct.items():
        print(f"  {ctype:<30} : {count:>5,}  ({count/total*100:.1f}%)")

    # ── Numerical summary ────────────────────────
    subsection("Numerical Feature Summary")
    desc = df.select_dtypes(include=[np.number]).describe().T
    desc["range"] = desc["max"] - desc["min"]
    desc["cv%"]   = (desc["std"] / desc["mean"].replace(0, np.nan) * 100).round(1)
    print(desc[["count", "mean", "std", "min", "max", "range", "cv%"]].to_string())

    # ── Categorical summary ──────────────────────
    subsection("Categorical Feature Summary")
    for col in categorical:
        uniques = df[col].nunique()
        top_val = df[col].value_counts().idxmax()
        top_pct = df[col].value_counts().iloc[0] / total * 100
        print(f"  {col:<35} : {uniques} unique  |  top → '{top_val}' ({top_pct:.1f}%)")

    return df


# ─────────────────────────────────────────────
# STAGE 2 — PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    section("STAGE 2 — Preprocessing")

    df = df.copy()

    # ── Label encode categoricals ────────────────
    subsection("Label Encoding")
    encoders = {}
    for col in CATEGORICAL_ENCODE:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col]) # type: ignore
        encoders[col] = le
        print(f"  {col:<30} : {list(le.classes_)}")

    # Encode cell_type separately (used as feature in disease classification)
    le_cell = LabelEncoder()
    df["cell_type_enc"] = le_cell.fit_transform(df["cell_type"]) # type: ignore
    encoders["cell_type"] = le_cell
    print(f"  {'cell_type':<30} : {list(le_cell.classes_)}")

    # Encode disease_category (target 2)
    le_disease = LabelEncoder()
    df["disease_category_enc"] = le_disease.fit_transform(df["disease_category"]) # type: ignore
    encoders["disease_category"] = le_disease
    print(f"  {'disease_category':<30} : {list(le_disease.classes_)}")

    # ── Build feature matrix ─────────────────────
    subsection("Feature Matrix")
    exclude = ["cell_id", "cell_type", "disease_category",
               "anomaly_label", "disease_category_enc"]
    feature_cols = [c for c in df.columns if c not in exclude]
    print(f"  Feature columns ({len(feature_cols)}):")
    for c in feature_cols:
        print(f"    {c}")

    X = df[feature_cols].copy()
    y_anomaly  = df["anomaly_label"].values
    y_disease  = df["disease_category_enc"].values

    # ── Scale ────────────────────────────────────
    subsection("Scaling (StandardScaler)")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
    print(f"  Applied StandardScaler to {X_scaled.shape[1]} features")

    # ── Train / Val / Test split ─────────────────
    subsection("Train / Validation / Test Split")
    # Step 1: hold out test set
    X_trainval, X_test, y_a_trainval, y_a_test, y_d_trainval, y_d_test = train_test_split(
        X_scaled, y_anomaly, y_disease,
        test_size=TEST_SIZE,
        stratify=y_anomaly, # type: ignore
        random_state=RANDOM_SEED
    )
    # Step 2: split train/val from remaining
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_a_train, y_a_val, y_d_train, y_d_val = train_test_split(
        X_trainval, y_a_trainval, y_d_trainval,
        test_size=val_frac,
        stratify=y_a_trainval,
        random_state=RANDOM_SEED
    )

    total = len(df)
    print(f"  Total   : {total:,}")
    print(f"  Train   : {len(X_train):,}  ({len(X_train)/total*100:.1f}%)")
    print(f"  Val     : {len(X_val):,}  ({len(X_val)/total*100:.1f}%)")
    print(f"  Test    : {len(X_test):,}  ({len(X_test)/total*100:.1f}%)")

    # Verify stratification
    print(f"\n  anomaly_label balance check:")
    for name, y in [("Train", y_a_train), ("Val", y_a_val), ("Test", y_a_test)]:
        n0, n1 = (y == 0).sum(), (y == 1).sum()
        print(f"    {name:<6}: Normal={n0}  Anomaly={n1}  ratio={n0/n1:.2f}:1")

    splits = {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_a_train": y_a_train, "y_a_val": y_a_val, "y_a_test": y_a_test,
        "y_d_train": y_d_train, "y_d_val": y_d_val, "y_d_test": y_d_test,
        "feature_cols": feature_cols,
    }

    meta = {
        "encoders": encoders,
        "scaler": scaler,
        "le_disease": le_disease,
        "le_cell": le_cell,
        "scale_pos_weight": float((y_anomaly == 0).sum() / (y_anomaly == 1).sum()), # type: ignore
    }

    print(f"\n  scale_pos_weight : {meta['scale_pos_weight']:.4f}")
    print("\n  Preprocessing complete.")

    return splits, meta


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "█" * 60)
    print("  RBC ANOMALY DETECTION — ML PIPELINE")
    print("█" * 60)

    # Stage 1
    df = load_dataset()

    # Stage 2
    splits, meta = preprocess(df)

    # Stages 3-6 will be added here progressively
    # from models.train_anomaly import train_anomaly_classifier
    # from models.shap_analysis  import run_shap
    # from models.train_disease  import train_disease_classifier
    # from models.nlp_report     import generate_report

    print("\n" + "█" * 60)
    print("  PIPELINE READY — proceed to Stage 3 (XGBoost)")
    print("█" * 60 + "\n")

    return df, splits, meta


if __name__ == "__main__":
    df, splits, meta = main()