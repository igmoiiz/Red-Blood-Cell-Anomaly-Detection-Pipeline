import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data"
CLEAN_CSV   = DATASET_DIR / "blood_cell_anomaly_clean.csv"

RANDOM_SEED = 42
TEST_SIZE   = 0.15
VAL_SIZE    = 0.15

# Nominal categoricals — no inherent order
NOMINAL_FEATURES = [
    "patient_age_group",
    "patient_sex",
    "dataset_source",
    "staining_protocol",
    "microscope_model",
]

# Explicit categories (fixed order, production-safe)
NOMINAL_CATEGORIES = {
    "patient_age_group" : ["Adult", "Elderly", "Pediatric"],
    "patient_sex"       : ["F", "M"],
    "dataset_source"    : ["CytoData", "PBC_Dataset", "Raabin_WBC"],
    "staining_protocol" : ["Giemsa", "May_Grunwald_Giemsa", "Wright"],
    "microscope_model"  : ["Leica_DM2000", "Olympus_BX51", "Zeiss_Axio"],
}

CELL_TYPE_CATEGORIES = [
    "Artefact", "Basophil", "Blast_Cell", "Elliptocyte", "Eosinophil",
    "Hypersegmented_Neutrophil", "Lymphocyte", "Monocyte", "Neutrophil",
    "Normal_RBC", "Platelet", "Prolymphocyte", "Reactive_Lymphocyte",
    "Schistocyte", "Sickle_Cell", "Smudge_Cell", "Spherocyte",
    "Target_Cell", "Toxic_Granulation",
]

DISEASE_CATEGORIES = [
    "Anemia", "Artefact", "Infection", "Leukemia",
    "Normal_Platelet", "Normal_RBC", "Normal_WBC", "Sickle_Cell_Anemia",
]

# Explicit encoded features
CELL_TYPE_ENCODED = ["cell_type_enc"]

np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def section(title: str) -> None:
    print(f"\n{'═'*60}\n  {title}\n{'═'*60}")


def subsection(title: str) -> None:
    print(f"\n  {'─'*56}\n  {title}\n  {'─'*56}")


# ─────────────────────────────────────────────
# STAGE 1 — LOAD
# ─────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    section("STAGE 1 — Load Dataset")

    if not CLEAN_CSV.exists():
        raise FileNotFoundError(f"Dataset not found: {CLEAN_CSV}")

    df = pd.read_csv(CLEAN_CSV)
    print(f"  Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
    return df


# ─────────────────────────────────────────────
# STAGE 2 — PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    section("STAGE 2 — Preprocessing")

    df = df.copy()

    # ── Targets (fixed mapping, no leakage) ──────────────────────────
    y_anomaly = df["anomaly_label"].values.astype(int)

    disease_map = {cat: i for i, cat in enumerate(DISEASE_CATEGORIES)}
    y_disease   = df["disease_category"].map(disease_map).values.astype(int)

    cell_map = {cat: i for i, cat in enumerate(CELL_TYPE_CATEGORIES)}
    df["cell_type_enc"] = df["cell_type"].map(cell_map).astype(int)

    # ── Drop non-features ────────────────────────────────────────────
    drop = ["cell_id", "cell_type", "anomaly_label", "disease_category"]
    df_features = df.drop(columns=drop)

    # Enforce strict column usage (no dynamic inference)
    nominal_cols   = NOMINAL_FEATURES
    numerical_cols = CELL_TYPE_ENCODED + [c for c in df_features.columns if c not in nominal_cols and c not in CELL_TYPE_ENCODED]

    subsection("Feature Summary")
    print(f"  Numerical: {len(numerical_cols)}")
    print(f"  Nominal  : {len(nominal_cols)}")

    # ── Split FIRST (no leakage) ─────────────────────────────────────
    subsection("Train / Val / Test Split")

    X_trainval, X_test, ya_trainval, ya_test, yd_trainval, yd_test = train_test_split(
        df_features, y_anomaly, y_disease,
        test_size=TEST_SIZE,
        stratify=y_anomaly, # type: ignore
        random_state=RANDOM_SEED,
    )

    val_frac = VAL_SIZE / (1 - TEST_SIZE)

    X_train, X_val, ya_train, ya_val, yd_train, yd_val = train_test_split(
        X_trainval, ya_trainval, yd_trainval,
        test_size=val_frac,
        stratify=ya_trainval,
        random_state=RANDOM_SEED,
    )

    print(f"  Train: {len(X_train):,}")
    print(f"  Val  : {len(X_val):,}")
    print(f"  Test : {len(X_test):,}")

    # ── Preprocessing Pipeline (correct, leak-free) ──────────────────
    subsection("Encoding + Scaling Pipeline")

    categorical_transformer = OneHotEncoder(
        categories=[NOMINAL_CATEGORIES[col] for col in nominal_cols],
        handle_unknown="ignore",  # Unknown categories produce all-zero rows; document for production awareness
        sparse_output=False,
    )

    numerical_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, nominal_cols),
        ]
    )

    # Fit ONLY on train
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed   = preprocessor.transform(X_val)
    X_test_processed  = preprocessor.transform(X_test)

    # Get feature names for SHAP compatibility
    feature_names = preprocessor.get_feature_names_out()
    print(f"  Processed feature size: {X_train_processed.shape[1]}")

    # Convert to DataFrames for named features (required for SHAP)
    X_train_processed = pd.DataFrame(X_train_processed, columns=feature_names) # type: ignore
    X_val_processed   = pd.DataFrame(X_val_processed, columns=feature_names) # type: ignore
    X_test_processed  = pd.DataFrame(X_test_processed, columns=feature_names) # type: ignore

    # ── scale_pos_weight (NO leakage) ────────────────────────────────
    scale_pos_weight = float((ya_train == 0).sum() / (ya_train == 1).sum())

    subsection("Summary")
    print(f"  scale_pos_weight: {scale_pos_weight:.4f}")

    splits = {
        "X_train": X_train_processed,
        "X_val": X_val_processed,
        "X_test": X_test_processed,
        "ya_train": ya_train,
        "ya_val": ya_val,
        "ya_test": ya_test,
        "yd_train": yd_train,
        "yd_val": yd_val,
        "yd_test": yd_test,
    }

    meta = {
        "preprocessor": preprocessor,
        "disease_map": disease_map,
        "disease_map_inv": {v: k for k, v in disease_map.items()},
        "cell_map": cell_map,
        "cell_map_inv": {v: k for k, v in cell_map.items()},
        "scale_pos_weight": scale_pos_weight,
        "nominal_cols": nominal_cols,
        "numerical_cols": numerical_cols,
        "feature_cols": feature_names,
    }

    saved_dir = BASE_DIR / "models" / "saved"
    saved_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(meta, saved_dir / "pipeline_meta.joblib")
    print(f"\n  [saved] models/saved/pipeline_meta.joblib")

    return splits, meta


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "█" * 60)
    print("  RBC ANOMALY DETECTION — ML PIPELINE")
    print("█" * 60)

    df = load_dataset()
    splits, meta = preprocess(df)

    print("\n" + "█" * 60)
    print("  PIPELINE READY — CLEAN, LEAK-FREE")
    print("█" * 60 + "\n")

    return df, splits, meta


if __name__ == "__main__":
    df, splits, meta = main()