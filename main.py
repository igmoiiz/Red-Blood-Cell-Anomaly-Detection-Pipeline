import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "data"
CLEAN_CSV   = DATASET_DIR / "blood_cell_anomaly_clean.csv"

RANDOM_SEED = 42
TEST_SIZE   = 0.15
VAL_SIZE    = 0.15   # fraction of total, carved from train+val remainder

# Nominal categoricals — no inherent order
NOMINAL_FEATURES = [
    "patient_age_group",
    "patient_sex",
    "dataset_source",
    "staining_protocol",
    "microscope_model",
]

# Known category values per nominal — explicit, not inferred from data
# Prevents unseen-category errors in production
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

np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def section(title: str) -> None:
    print(f"\n{'═'*60}\n  {title}\n{'═'*60}")


def subsection(title: str) -> None:
    print(f"\n  {'─'*56}\n  {title}\n  {'─'*56}")


# ─────────────────────────────────────────────
# STAGE 1 — LOAD & DESCRIBE
# ─────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    section("STAGE 1 — Load & Describe Dataset")

    if not CLEAN_CSV.exists():
        raise FileNotFoundError(
            f"Clean dataset not found: {CLEAN_CSV}\n"
            "Run eda/eda.py first to generate it."
        )

    df = pd.read_csv(CLEAN_CSV)

    subsection("Basic Info")
    print(f"  Rows        : {df.shape[0]:,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Memory      : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    print(f"  Missing vals: {df.isnull().sum().sum()}")

    subsection("Column Types")
    numerical   = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical = df.select_dtypes(include=["object"]).columns.tolist()
    print(f"  Numerical   ({len(numerical)}) : {numerical}")
    print(f"  Categorical ({len(categorical)}) : {categorical}")

    subsection("Target 1 — anomaly_label")
    vc    = df["anomaly_label"].value_counts()
    total = len(df)
    print(f"  Normal  (0) : {vc[0]:,}  ({vc[0]/total*100:.1f}%)")
    print(f"  Anomaly (1) : {vc[1]:,}  ({vc[1]/total*100:.1f}%)")
    print(f"  Imbalance   : {vc[0]/vc[1]:.2f}:1")
    print(f"  scale_pos_weight : {vc[0]/vc[1]:.4f}")

    subsection("Target 2 — disease_category  (8 classes)")
    dc = df["disease_category"].value_counts()
    for cat, count in dc.items():
        print(f"  {cat:<25} : {count:>5,}  ({count/total*100:.1f}%)")

    subsection("Target 3 — cell_type  (19 classes)")
    ct = df["cell_type"].value_counts()
    for ctype, count in ct.items():
        print(f"  {ctype:<30} : {count:>5,}  ({count/total*100:.1f}%)")

    subsection("Numerical Feature Summary")
    desc        = df.select_dtypes(include=[np.number]).describe().T
    desc["range"] = desc["max"] - desc["min"]
    desc["cv%"]   = (desc["std"] / desc["mean"].replace(0, np.nan) * 100).round(1)
    print(desc[["count", "mean", "std", "min", "max", "range", "cv%"]].to_string())

    subsection("Categorical Feature Summary")
    for col in categorical:
        top_val = df[col].value_counts().idxmax()
        top_pct = df[col].value_counts().iloc[0] / total * 100
        print(f"  {col:<35} : {df[col].nunique()} unique  |  "
              f"top → '{top_val}' ({top_pct:.1f}%)")

    return df


# ─────────────────────────────────────────────
# STAGE 2 — PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    section("STAGE 2 — Preprocessing")

    df = df.copy()

    # ── Build raw feature/target arrays before any fitting ──────────
    # Targets extracted before encoding so they stay as clean integers
    y_anomaly = df["anomaly_label"].values.astype(int)

    # disease_category → integer target (manual mapping, no encoder needed)
    disease_map = {cat: i for i, cat in enumerate(sorted(df["disease_category"].unique()))}
    y_disease   = df["disease_category"].map(disease_map).values.astype(int)

    subsection("Disease Category → Integer Mapping")
    for cat, idx in disease_map.items():
        print(f"  {idx}  →  {cat}")

    # cell_type → integer (manual mapping)
    cell_map  = {cat: i for i, cat in enumerate(sorted(df["cell_type"].unique()))}
    df["cell_type_enc"] = df["cell_type"].map(cell_map).astype(int)

    subsection("Cell Type → Integer Mapping")
    for cat, idx in cell_map.items():
        print(f"  {idx:>2}  →  {cat}")

    # ── Drop non-feature columns ─────────────────────────────────────
    drop = ["cell_id", "cell_type", "anomaly_label", "disease_category"]
    df_features = df.drop(columns=drop)

    # Identify which columns are still object (the nominal categoricals)
    nominal_cols  = df_features.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()

    subsection("Feature Matrix")
    print(f"  Total features   : {df_features.shape[1]}")
    print(f"  Numerical  ({len(numerical_cols)}) : {numerical_cols}")
    print(f"  Nominal    ({len(nominal_cols)}) : {nominal_cols}")

    # ── Train / Val / Test split BEFORE fitting any encoder/scaler ───
    # FIX 2 + FIX 1: split first, fit on train only
    subsection("Train / Validation / Test Split  (stratified on anomaly_label)")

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

    total = len(df)
    print(f"  Total   : {total:,}")
    print(f"  Train   : {len(X_train):,}  ({len(X_train)/total*100:.1f}%)")
    print(f"  Val     : {len(X_val):,}  ({len(X_val)/total*100:.1f}%)")
    print(f"  Test    : {len(X_test):,}  ({len(X_test)/total*100:.1f}%)")

    print(f"\n  Stratification check (anomaly_label):")
    for name, y in [("Train", ya_train), ("Val", ya_val), ("Test", ya_test)]:
        n0, n1 = (y == 0).sum(), (y == 1).sum()
        print(f"    {name:<6}: Normal={n0}  Anomaly={n1}  ratio={n0/n1:.2f}:1")

    # ── FIX 3: OrdinalEncoder fit on train only ──────────────────────
    subsection("Encoding — OrdinalEncoder  (fit on train only)")

    # Build explicit category lists in the right column order
    cat_categories = [NOMINAL_CATEGORIES[col] for col in nominal_cols]

    enc = OrdinalEncoder(
        categories=cat_categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1,          # unseen category → -1, won't crash
        dtype=np.float64,
    )

    X_train  = X_train.copy()
    X_val    = X_val.copy()
    X_test   = X_test.copy()

    # Fit ONLY on training data
    X_train[nominal_cols] = enc.fit_transform(X_train[nominal_cols])
    # Transform val and test using train-fitted encoder
    X_val[nominal_cols]   = enc.transform(X_val[nominal_cols])
    X_test[nominal_cols]  = enc.transform(X_test[nominal_cols])

    print(f"  Fitted on X_train ({len(X_train):,} rows) only")
    for col, cats in zip(nominal_cols, enc.categories_):
        print(f"  {col:<30} : {list(cats)}") # type: ignore

    # ── FIX 1: StandardScaler fit on train only ──────────────────────
    subsection("Scaling — StandardScaler  (fit on train only)")

    feature_cols = X_train.columns.tolist()
    scaler = StandardScaler()

    # Fit ONLY on training data
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_cols,
        index=X_train.index,
    )
    # Transform val and test using train-fitted scaler
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        columns=feature_cols,
        index=X_val.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_cols,
        index=X_test.index,
    )

    print(f"  Fitted on X_train ({len(X_train):,} rows) only")
    print(f"  Features scaled   : {len(feature_cols)}")
    print(f"  X_train mean check (should be ~0): "
          f"{X_train_scaled.mean().abs().mean():.6f}")
    print(f"  X_val   mean check (may not be 0): "
          f"{X_val_scaled.mean().abs().mean():.6f}")

    # ── Package outputs ──────────────────────────────────────────────
    scale_pos_weight = float((y_anomaly == 0).sum() / (y_anomaly == 1).sum()) # type: ignore

    subsection("Preprocessing Summary")
    print(f"  Feature count    : {len(feature_cols)}")
    print(f"  scale_pos_weight : {scale_pos_weight:.4f}")
    print(f"  Disease classes  : {disease_map}")
    print(f"  Preprocessing complete — ready for Stage 3")

    splits = {
        "X_train"  : X_train_scaled,
        "X_val"    : X_val_scaled,
        "X_test"   : X_test_scaled,
        "ya_train" : ya_train,
        "ya_val"   : ya_val,
        "ya_test"  : ya_test,
        "yd_train" : yd_train,
        "yd_val"   : yd_val,
        "yd_test"  : yd_test,
        "feature_cols" : feature_cols,
    }

    meta = {
        "encoder"          : enc,
        "scaler"           : scaler,
        "nominal_cols"     : nominal_cols,
        "disease_map"      : disease_map,
        "disease_map_inv"  : {v: k for k, v in disease_map.items()},
        "cell_map"         : cell_map,
        "cell_map_inv"     : {v: k for k, v in cell_map.items()},
        "scale_pos_weight" : scale_pos_weight,
        "feature_cols"     : feature_cols,
    }

    return splits, meta


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "█" * 60)
    print("  RBC ANOMALY DETECTION — ML PIPELINE")
    print("█" * 60)

    df             = load_dataset()
    splits, meta   = preprocess(df)

    # Stages 3–6 plugged in here progressively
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