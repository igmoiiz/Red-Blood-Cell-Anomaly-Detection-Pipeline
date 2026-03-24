import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import xgboost as xgb
from pathlib import Path
from sklearn.metrics import (
    f1_score, confusion_matrix, classification_report,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR    = Path(__file__).resolve().parent
PLOTS_DIR   = BASE_DIR.parent / "plots" / "models" / "disease"
RESULTS_DIR = BASE_DIR / "results"
SAVED_DIR   = BASE_DIR / "saved"
DPI         = 150
RANDOM_SEED = 42
N_TRIALS    = 50

def section(title: str) -> None:
    print(f"\n{'═'*60}\n  {title}\n{'═'*60}")

def save_plot(fig, filename: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] plots/models/disease/{filename}")

def build_objective(X_train, yd_train, X_val, yd_val, num_class):
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective"        : "multi:softprob",
            "eval_metric"      : "mlogloss",
            "num_class"        : num_class,
            "tree_method"      : "hist",
            "device"           : "cpu",
            "random_state"     : RANDOM_SEED,
            "verbosity"        : 0,
            
            "n_estimators"     : trial.suggest_int("n_estimators", 100, 600),
            "max_depth"        : trial.suggest_int("max_depth", 3, 9),
            "learning_rate"    : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample"        : trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight" : trial.suggest_int("min_child_weight", 1, 10),
            "gamma"            : trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha"        : trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda"       : trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }

        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, yd_train,
            eval_set=[(X_val, yd_val)],
            verbose=False,
        )

        preds = model.predict(X_val)
        return f1_score(yd_val, preds, average="macro")
    return objective

def plot_confusion(yd_test, preds, labels) -> None:
    cm = confusion_matrix(yd_test, preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels,
                yticklabels=labels,
                linewidths=1, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix — Disease Category", fontsize=13)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    save_plot(fig, "disease_confusion_matrix.png")

def plot_per_class_f1(yd_test, preds, labels) -> None:
    report = classification_report(yd_test, preds, target_names=labels, output_dict=True, zero_division=0)
    class_names = []
    f1_scores = []
    for cls in labels:
        if cls in report:
            class_names.append(cls)
            f1_scores.append(report[cls]["f1-score"])
            
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(class_names[::-1], f1_scores[::-1], color="#2ecc71")
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Class F1 Score (Disease Categories)")
    for i, v in enumerate(f1_scores[::-1]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=10)
    plt.xlim(0, 1.1)
    plt.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    save_plot(fig, "disease_per_class_f1.png")

def plot_feature_importance(model, feature_names) -> None:
    importance = model.feature_importances_
    fi = pd.Series(importance, index=feature_names).sort_values(ascending=False)
    top_n = fi.head(25)

    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#2ecc71" if i < 5 else "#27ae60" if i < 15 else "#95a5a6"
              for i in range(len(top_n))]
    ax.barh(top_n.index[::-1], top_n.values[::-1], color=colors[::-1]) # type: ignore
    ax.set_title("XGBoost Feature Importance (Gain) — Top 25\nDisease Classification",
                 fontsize=12)
    ax.set_xlabel("Importance Score")
    ax.axvline(top_n.values.mean(), color="gray", linestyle="--", lw=1.2, label="mean") # type: ignore
    ax.legend(fontsize=9)
    plt.tight_layout()
    save_plot(fig, "disease_feature_importance.png")

def train_disease_classifier(splits: dict, meta: dict):
    section("STAGE 5 — XGBoost Multi-class Disease Classifier")

    X_train   = splits["X_train"]
    X_val     = splits["X_val"]
    X_test    = splits["X_test"]
    yd_train  = splits["yd_train"]
    yd_val    = splits["yd_val"]
    yd_test   = splits["yd_test"]

    disease_map_inv = meta["disease_map_inv"]
    num_class = len(disease_map_inv)
    labels = [disease_map_inv[i] for i in range(num_class)]

    feature_names = list(meta["preprocessor"].get_feature_names_out())

    print(f"  Train: {X_train.shape}")
    print(f"  Val  : {X_val.shape}")
    print(f"  Test : {X_test.shape}")
    print(f"  Classes : {num_class} -> {labels}")

    print(f"\n  Optuna Hyperparameter Tuning ({N_TRIALS} trials)...")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )

    objective = build_objective(X_train, yd_train, X_val, yd_val, num_class)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    best_params = study.best_params
    print(f"\n  Best Val Macro F1: {study.best_value:.4f}")
    
    print("\n  Training Final Model (train + val combined)...")
    X_trainval  = pd.concat([X_train, X_val], ignore_index=True)
    yd_trainval = np.concatenate([yd_train, yd_val])

    final_params = {
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "num_class": num_class,
        "tree_method": "hist",
        "device": "cpu",
        "random_state": RANDOM_SEED,
        "verbosity": 0,
        **best_params,
    }

    final_model = xgb.XGBClassifier(**final_params)
    final_model.fit(X_trainval, yd_trainval)
    print(f"  Model trained on {len(yd_trainval):,} samples.")

    print("\n  Evaluating on Test Set...")
    preds = final_model.predict(X_test)
    
    f1_macro = f1_score(yd_test, preds, average="macro")
    f1_micro = f1_score(yd_test, preds, average="micro")
    
    report_text = classification_report(yd_test, preds, target_names=labels, zero_division=0)
    print(f"  Macro F1: {f1_macro:.4f}")
    print(f"  Micro F1: {f1_micro:.4f}\n")
    print(report_text)

    # Plots
    plot_confusion(yd_test, preds, labels)
    plot_per_class_f1(yd_test, preds, labels)
    plot_feature_importance(final_model, feature_names)

    # Save
    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    model_path = SAVED_DIR / "disease_model.json"
    final_model.save_model(model_path)
    print(f"\n  [saved] models/saved/disease_model.json")

    # Results
    results = {
        "best_params": best_params,
        "test_f1_macro": f1_macro,
        "test_f1_micro": f1_micro,
    }
    with open(RESULTS_DIR / "disease_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n  Stage 5 complete.")

if __name__ == "__main__":
    import sys
    sys.path.append(str(BASE_DIR.parent))
    from main import main as run_preprocess
    _, splits, meta = run_preprocess()
    train_disease_classifier(splits, meta)
