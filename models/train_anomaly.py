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
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR    = Path(__file__).resolve().parent
PLOTS_DIR   = BASE_DIR.parent / "plots" / "models"
RESULTS_DIR = BASE_DIR / "results"
SAVED_DIR   = BASE_DIR / "saved"
DPI         = 150
RANDOM_SEED = 42
N_TRIALS    = 50


def section(title: str) -> None:
    print(f"\n{'═'*60}\n  {title}\n{'═'*60}")


def subsection(title: str) -> None:
    print(f"\n  {'─'*56}\n  {title}\n  {'─'*56}")


def save_plot(fig, filename: str) -> None:
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] plots/models/{filename}")


# ─────────────────────────────────────────────
# OPTUNA OBJECTIVE
# ─────────────────────────────────────────────

def build_objective(X_train, ya_train, X_val, ya_val, scale_pos_weight):

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective"        : "binary:logistic",
            "eval_metric"      : "aucpr",
            "tree_method"      : "hist",
            "device"           : "cuda",
            "random_state"     : RANDOM_SEED,
            "verbosity"        : 0,
            "scale_pos_weight" : scale_pos_weight,

            # Tuned hyperparameters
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
            X_train, ya_train,
            eval_set=[(X_val, ya_val)],
            verbose=False,
        )

        preds = model.predict_proba(X_val)[:, 1]
        return average_precision_score(ya_val, preds) # type: ignore

    return objective


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────

def plot_roc(ya_test, probs, auc_score: float) -> None:
    fpr, tpr, _ = roc_curve(ya_test, probs)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#e74c3c", lw=2,
            label=f"XGBoost (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Anomaly Detection", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    save_plot(fig, "anomaly_roc_curve.png")


def plot_pr(ya_test, probs, pr_auc: float) -> None:
    precision, recall, _ = precision_recall_curve(ya_test, probs)
    baseline = ya_test.mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color="#3498db", lw=2,
            label=f"XGBoost (PR-AUC = {pr_auc:.4f})")
    ax.axhline(baseline, color="gray", linestyle="--", lw=1,
               label=f"Baseline (prevalence = {baseline:.2f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve — Anomaly Detection", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    save_plot(fig, "anomaly_pr_curve.png")


def plot_confusion(ya_test, preds) -> None:
    cm = confusion_matrix(ya_test, preds)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    labels = np.array(
        [[f"{cm[i,j]}\n({cm_pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)]
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"],
                linewidths=1, ax=ax, annot_kws={"size": 13})
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title("Confusion Matrix — Anomaly Detection", fontsize=13)
    plt.tight_layout()
    save_plot(fig, "anomaly_confusion_matrix.png")


def plot_feature_importance(model, feature_names) -> None:
    importance = model.feature_importances_
    fi = pd.Series(importance, index=feature_names).sort_values(ascending=False)
    top_n = fi.head(25)

    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#e74c3c" if i < 5 else "#3498db" if i < 15 else "#95a5a6"
              for i in range(len(top_n))]
    ax.barh(top_n.index[::-1], top_n.values[::-1], color=colors[::-1]) # type: ignore
    ax.set_title("XGBoost Feature Importance (Gain) — Top 25\nAnomaly Detection",
                 fontsize=12)
    ax.set_xlabel("Importance Score")
    ax.axvline(top_n.values.mean(), color="gray", linestyle="--", # type: ignore
               lw=1.2, label="mean importance")
    ax.legend(fontsize=9)
    plt.tight_layout()
    save_plot(fig, "anomaly_feature_importance.png")


def plot_learning_curve(estimator, X, y, cv, title="Learning Curve (XGBoost)") -> None:
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring="average_precision", random_state=RANDOM_SEED
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std  = np.std(train_scores, axis=1)
    test_mean  = np.mean(test_scores, axis=1)
    test_std   = np.std(test_scores, axis=1)
    
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(train_sizes, train_mean, "o-", color="#e74c3c", label="Training Score (PR-AUC)")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#e74c3c")
    
    ax.plot(train_sizes, test_mean, "s-", color="#3498db", label="Cross-validation Score (PR-AUC)")
    ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.15, color="#3498db")
    
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Training Examples", fontsize=12)
    ax.set_ylabel("PR-AUC Score", fontsize=12)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_plot(fig, "anomaly_learning_curve.png")

def plot_cv_results(cv_results: dict) -> None:
    metrics = {
        "F1 (Val)": cv_results["test_f1"],
        "ROC-AUC (Val)": cv_results["test_roc_auc"],
        "PR-AUC (Val)": cv_results["test_pr_auc"]
    }
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=pd.DataFrame(metrics), palette="Set2", ax=ax, width=0.5)
    sns.stripplot(data=pd.DataFrame(metrics), color=".25", size=6, ax=ax, alpha=0.6)
    
    ax.set_title("15-Fold Cross Validation Results Distribution", fontsize=13)
    ax.set_ylabel("Score", fontsize=12)
    ax.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    save_plot(fig, "anomaly_cv_distribution.png")



# ─────────────────────────────────────────────
# MAIN TRAIN FUNCTION
# ─────────────────────────────────────────────

def train_anomaly_classifier(splits: dict, meta: dict) -> xgb.XGBClassifier:
    section("STAGE 3 — XGBoost Binary Anomaly Classifier")

    X_train   = splits["X_train"]
    X_val     = splits["X_val"]
    X_test    = splits["X_test"]
    ya_train  = splits["ya_train"]
    ya_val    = splits["ya_val"]
    ya_test   = splits["ya_test"]
    spw       = meta["scale_pos_weight"]

    # Get feature names from preprocessor
    feature_names = list(meta["preprocessor"].get_feature_names_out())

    subsection(f"Dataset sizes")
    print(f"  Train : {X_train.shape}  |  Anomaly={ya_train.sum()}  Normal={(ya_train==0).sum()}")
    print(f"  Val   : {X_val.shape}    |  Anomaly={ya_val.sum()}  Normal={(ya_val==0).sum()}")
    print(f"  Test  : {X_test.shape}   |  Anomaly={ya_test.sum()}  Normal={(ya_test==0).sum()}")
    print(f"  scale_pos_weight : {spw:.4f}")

    # ── Optuna tuning ────────────────────────────────────────────────
    subsection(f"Optuna Hyperparameter Tuning  ({N_TRIALS} trials)")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5),
    )

    objective = build_objective(X_train, ya_train, X_val, ya_val, spw)

    print(f"  Optimizing PR-AUC on validation set...")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    best_params = study.best_params
    best_val_prauc = study.best_value
    print(f"\n  Best Val PR-AUC : {best_val_prauc:.4f}")
    print(f"  Best params:")
    for k, v in best_params.items():
        print(f"    {k:<25} : {v}")

    # ── Find Best Threshold on Val Set ───────────────────────────────
    subsection("Finding Best Threshold (on val set)")
    
    val_model = xgb.XGBClassifier(**{
        "objective"        : "binary:logistic",
        "eval_metric"      : "aucpr",
        "tree_method"      : "hist",
        "device"           : "cuda",
        "random_state"     : RANDOM_SEED,
        "verbosity"        : 0,
        "scale_pos_weight" : spw,
        **best_params,
    })
    val_model.fit(X_train, ya_train, verbose=False)
    
    val_probs = val_model.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.2, 0.8, 0.01)
    best_thresh, best_f1 = 0.5, 0.0
    for t in thresholds:
        f1 = f1_score(ya_val, (val_probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t

    print(f"  Best threshold (from val F1): {best_thresh:.2f}")

    # ── Train final model on train+val ──────────────────────────────
    subsection("Training Final Model  (train + val combined)")

    X_trainval  = pd.concat([X_train, X_val], ignore_index=True)
    ya_trainval = np.concatenate([ya_train, ya_val])

    final_params = {
        "objective"        : "binary:logistic",
        "eval_metric"      : "aucpr",
        "tree_method"      : "hist",
        "device"           : "cuda",
        "random_state"     : RANDOM_SEED,
        "verbosity"        : 0,
        "scale_pos_weight" : spw,
        **best_params,
    }

    final_model = xgb.XGBClassifier(**final_params)
    final_model.fit(X_trainval, ya_trainval, verbose=False)
    print(f"  Model trained on {len(ya_trainval):,} samples")

    # ── Test set evaluation ──────────────────────────────────────────
    subsection("Test Set Evaluation")

    probs = final_model.predict_proba(X_test)[:, 1]
    preds = (probs >= best_thresh).astype(int)

    # Metrics
    f1       = f1_score(ya_test, preds, zero_division=0)
    roc_auc  = roc_auc_score(ya_test, probs)
    pr_auc   = average_precision_score(ya_test, probs)
    report   = classification_report(ya_test, preds,
                                     target_names=["Normal", "Anomaly"],
                                     zero_division=0)

    print(f"\n  F1 Score    : {f1:.4f}")
    print(f"  ROC-AUC     : {roc_auc:.4f}")
    print(f"  PR-AUC      : {pr_auc:.4f}")
    print(f"\n  Classification Report:\n")
    print(report)

    # ── Overfitting Analysis (15-Fold CV) ────────────────────────────
    subsection("Overfitting Analysis & Cross-Validation (15 Folds)")
    
    cv_kfold = StratifiedKFold(n_splits=15, shuffle=True, random_state=RANDOM_SEED)
    print("  Running 15-Fold Stratified Cross Validation on Train+Val sets...")
    
    cv_results = cross_validate(
        final_model, X_trainval, ya_trainval, cv=cv_kfold, 
        scoring={
            "f1": "f1",
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision"
        },
        return_train_score=True, n_jobs=-1
    )
    
    mean_val_f1 = np.mean(cv_results["test_f1"])
    std_val_f1  = np.std(cv_results["test_f1"])
    mean_val_pr = np.mean(cv_results["test_pr_auc"])
    std_val_pr  = np.std(cv_results["test_pr_auc"])
    
    mean_train_f1 = np.mean(cv_results["train_f1"])
    
    print(f"\n  [Cross-Validation Results]")
    print(f"  Mean Train F1   : {mean_train_f1:.4f}")
    print(f"  Mean Val F1     : {mean_val_f1:.4f} ± {std_val_f1:.4f}")
    print(f"  Mean Val PR-AUC : {mean_val_pr:.4f} ± {std_val_pr:.4f}")
    
    if mean_val_f1 > 0.99 and (mean_train_f1 - mean_val_f1) < 0.05:
        print("\n  💡 DIAGNOSIS: NOT OVERFITTING.")
        print("  The model achieves near perfect scores consistently across 15 hidden folds.")
        print("  This implies the dataset classes are highly separable based on the current features.")
        print("  Check feature importances — there might be a feature directly leaking the anomaly label (e.g. cytodiffusion_anomaly_score).")
    elif (mean_train_f1 - mean_val_f1) > 0.1:
        print("\n  ⚠️ DIAGNOSIS: OVERFITTING DETECTED.")
        print("  High train score but noticeably lower validation scores across folds.")

    # ── Plots ────────────────────────────────────────────────────────
    subsection("Saving Plots")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_roc(ya_test, probs, roc_auc) # type: ignore
    plot_pr(ya_test, probs, pr_auc) # type: ignore
    plot_confusion(ya_test, preds)
    plot_feature_importance(final_model, feature_names)
    
    print("  Generating Learning Curves...")
    plot_learning_curve(final_model, X_trainval, ya_trainval, cv=cv_kfold)
    plot_cv_results(cv_results)

    # ── Save model ───────────────────────────────────────────────────
    subsection("Saving Model + Results")
    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = SAVED_DIR / "anomaly_model.json"
    final_model.save_model(model_path)
    print(f"  [saved] models/saved/anomaly_model.json")

    # Save best params + metrics
    results = {
        "best_params"      : best_params,
        "best_val_pr_auc"  : best_val_prauc,
        "test_f1"          : f1,
        "test_roc_auc"     : roc_auc,
        "test_pr_auc"      : pr_auc,
        "best_threshold"   : best_thresh,
        "scale_pos_weight" : spw,
        "n_trials"         : N_TRIALS,
    }

    results_json_path = RESULTS_DIR / "anomaly_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"  [saved] models/results/anomaly_results.json")

    report_path = RESULTS_DIR / "anomaly_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("RBC Anomaly Detection — XGBoost Binary Classifier\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Threshold      : {best_thresh:.2f}\n")
        f.write(f"F1 Score       : {f1:.4f}\n")
        f.write(f"ROC-AUC        : {roc_auc:.4f}\n")
        f.write(f"PR-AUC         : {pr_auc:.4f}\n\n")
        f.write("Best Hyperparameters:\n")
        for k, v in best_params.items():
            f.write(f"  {k:<25} : {v}\n")
        f.write(f"\nClassification Report (Held-out Test Set):\n{report}\n")
        
        f.write("\n" + "=" * 55 + "\n")
        f.write("Overfitting & Cross-Validation Analysis (15-Folds)\n")
        f.write("=" * 55 + "\n")
        f.write(f"Mean Train F1     : {mean_train_f1:.4f}\n")
        f.write(f"Mean Val F1       : {mean_val_f1:.4f} ± {std_val_f1:.4f}\n")
        f.write(f"Mean Val PR-AUC   : {mean_val_pr:.4f} ± {std_val_pr:.4f}\n")
        f.write(f"Mean Val ROC-AUC  : {np.mean(cv_results['test_roc_auc']):.4f} ± {np.std(cv_results['test_roc_auc']):.4f}\n")
        f.write("\nCONCLUSION:\n")
        if mean_val_f1 > 0.99 and (mean_train_f1 - mean_val_f1) < 0.05:
            f.write("The model generalizes perfectly across all 15 hidden subsets.\n")
            f.write("It is NOT cramming/overfitting. Rather, the dataset classes are highly separable.\n")
        elif (mean_train_f1 - mean_val_f1) > 0.1:
            f.write("The model shows signs of overfitting (Train score is significantly higher than Val score).\n")
            
    print(f"  [saved] models/results/anomaly_report.txt")

    print(f"\n  Stage 3 complete.")
    return final_model

if __name__ == "__main__":
    import sys
    # Add root directory to path to import main
    sys.path.append(str(BASE_DIR.parent))
    from main import main as run_preprocess
    
    # Needs splits and meta from Stage 1 & 2
    _, splits, meta = run_preprocess()
    train_anomaly_classifier(splits, meta)
