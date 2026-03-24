import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
PLOTS_DIR = BASE_DIR / "plots" / "eda"
MAIN_CSV  = BASE_DIR / "data/blood_cell_anomaly_detection.csv"
REF_CSV   = BASE_DIR / "data/cell_type_reference.csv"
BENCH_CSV = BASE_DIR / "data/cytodiffusion_benchmark_scores.csv"

RANDOM_SEED = 42
DPI         = 150

NUMERICAL_FEATURES = [
    "cell_diameter_um", "nucleus_area_pct", "chromatin_density",
    "cytoplasm_ratio", "circularity", "eccentricity",
    "granularity_score", "lobularity_score", "membrane_smoothness",
    "cell_area_px", "perimeter_px", "mean_r", "mean_g", "mean_b",
    "stain_intensity", "wbc_count_per_ul", "rbc_count_millions_per_ul",
    "hemoglobin_g_dl", "hematocrit_pct", "platelet_count_per_ul",
    "mcv_fl", "mchc_g_dl", "cytodiffusion_anomaly_score",
    "cytodiffusion_classification_confidence", "labeller_confidence_score",
]

MORPHOLOGICAL_FEATURES = [
    "cell_diameter_um", "nucleus_area_pct", "chromatin_density",
    "cytoplasm_ratio", "circularity", "eccentricity",
    "granularity_score", "lobularity_score", "membrane_smoothness",
]

CLINICAL_FEATURES = [
    "wbc_count_per_ul", "rbc_count_millions_per_ul", "hemoglobin_g_dl",
    "hematocrit_pct", "platelet_count_per_ul", "mcv_fl", "mchc_g_dl",
]

CATEGORICAL_FEATURES = [
    "cell_type", "disease_category", "patient_age_group",
    "patient_sex", "dataset_source", "staining_protocol",
    "microscope_model",
]

C_NORMAL  = "#2ecc71"
C_ANOMALY = "#e74c3c"
C_BLUE    = "#3498db"
C_PURPLE  = "#9b59b6"

np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def save(fig: plt.Figure, folder: str, filename: str) -> None: # type: ignore
    path = PLOTS_DIR / folder / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] plots/eda/{folder}/{filename}")


def section(title: str) -> None:
    print(f"\n{'─'*60}\n  {title}\n{'─'*60}")


def cap_outliers_iqr(df: pd.DataFrame, cols: list, factor: float = 1.5) -> pd.DataFrame:
    """
    Cap (Winsorize) outliers to IQR bounds instead of removing rows.
    Preserves all rows including clinically extreme classes like Sickle_Cell_Anemia.
    """
    df = df.copy()
    for col in cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lb = Q1 - factor * IQR
        ub = Q3 + factor * IQR
        df[col] = df[col].clip(lower=lb, upper=ub)
    return df


def slug(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_per_")


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────

def load_data():
    section("Loading data")
    df    = pd.read_csv(MAIN_CSV)
    ref   = pd.read_csv(REF_CSV)
    bench = pd.read_csv(BENCH_CSV)
    print(f"  Main   : {df.shape}")
    print(f"  Ref    : {ref.shape}")
    print(f"  Bench  : {bench.shape}")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print(f"  Missing: {len(missing)} columns" if len(missing) else "  Missing: none")
    return df, ref, bench


# ─────────────────────────────────────────────
# 01_raw
# ─────────────────────────────────────────────

def plot_raw(df: pd.DataFrame) -> None:
    section("01_raw — individual plots per feature")
    folder = "01_raw"

    # One histogram per numerical feature
    for col in NUMERICAL_FEATURES:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(df[col], bins=40, color=C_BLUE, edgecolor="white", alpha=0.85)
        mean_val = df[col].mean()
        ax.axvline(mean_val, color=C_ANOMALY, linestyle="--", lw=1.5,
                   label=f"mean = {mean_val:.2f}")
        ax.set_title(f"Distribution — {col}", fontsize=13)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        plt.tight_layout()
        save(fig, folder, f"hist_{slug(col)}.png")

    # One KDE per morphological feature — Normal vs Anomaly
    for col in MORPHOLOGICAL_FEATURES:
        fig, ax = plt.subplots(figsize=(9, 5))
        for label, color, name in [(0, C_NORMAL, "Normal"), (1, C_ANOMALY, "Anomaly")]:
            subset = df[df["anomaly_label"] == label][col]
            ax.hist(subset, bins=35, alpha=0.45, color=color, density=True, label=name)
            subset.plot.kde(ax=ax, color=color, lw=2.5)
        ax.set_title(f"KDE by Anomaly Label — {col}", fontsize=13)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=10)
        plt.tight_layout()
        save(fig, folder, f"kde_{slug(col)}.png")

    # One bar chart per categorical feature
    for col in CATEGORICAL_FEATURES:
        counts = df[col].value_counts()
        fig, ax = plt.subplots(figsize=(max(9, len(counts) * 1.1), 5))
        bars = ax.bar(counts.index, counts.values, # type: ignore
                      color=sns.color_palette("tab10", len(counts)), edgecolor="white")
        ax.set_title(f"Distribution — {col}", fontsize=13)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    str(int(bar.get_height())), ha="center", fontsize=9)
        plt.tight_layout()
        save(fig, folder, f"bar_{slug(col)}.png")

    print(f"\n  01_raw — {len(NUMERICAL_FEATURES)} histograms | "
          f"{len(MORPHOLOGICAL_FEATURES)} KDEs | {len(CATEGORICAL_FEATURES)} bar charts")


# ─────────────────────────────────────────────
# 02 + 03 — outlier analysis
# ─────────────────────────────────────────────

def plot_outlier_analysis(df: pd.DataFrame, folder: str) -> None:
    label = "Before Outlier Removal" if "before" in folder else "After Outlier Removal"
    section(f"{folder} — {label}")

    # One boxplot per morphological feature
    for col in MORPHOLOGICAL_FEATURES:
        fig, ax = plt.subplots(figsize=(8, 5))
        data_groups = [df[df["anomaly_label"] == l][col].values for l in [0, 1]]
        bp = ax.boxplot(data_groups, patch_artist=True, notch=False,
                        labels=["Normal", "Anomaly"], widths=0.5) # type: ignore
        for patch, color in zip(bp["boxes"], [C_NORMAL, C_ANOMALY]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(2)
        ax.set_title(f"Boxplot — {col}\n({label})", fontsize=12)
        ax.set_ylabel(col)
        plt.tight_layout()
        save(fig, folder, f"boxplot_{slug(col)}.png")

    # IQR outlier count summary
    outlier_counts = {}
    for col in NUMERICAL_FEATURES:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        outlier_counts[col] = int(
            ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
        )

    cols_sorted = sorted(outlier_counts, key=outlier_counts.get, reverse=True) # type: ignore
    vals = [outlier_counts[c] for c in cols_sorted]
    bar_colors = ["#e74c3c" if v > 50 else "#f39c12" if v > 20 else "#2ecc71" for v in vals]

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(cols_sorted, vals, color=bar_colors)
    ax.set_title(f"IQR Outlier Count per Feature\n({label})", fontsize=13)
    ax.set_xlabel("Outlier count (IQR ×1.5)")
    ax.axvline(50, color="red", linestyle="--", lw=1.2, label="50 threshold")
    ax.legend(fontsize=9)
    for i, v in enumerate(vals):
        if v > 0:
            ax.text(v + 1, i, str(v), va="center", fontsize=8)
    plt.tight_layout()
    save(fig, folder, "iqr_outlier_counts.png")

    # Z-score distribution — top 8 features individually
    top_features = cols_sorted[:8]
    for col in top_features:
        z = np.abs(stats.zscore(df[col]))
        n_extreme = int((z > 3).sum())
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(z, bins=40, color=C_PURPLE, edgecolor="white", alpha=0.8)
        ax.axvline(3, color="red", linestyle="--", lw=2, label="|z| = 3")
        ax.set_title(
            f"Z-Score Distribution — {col}\n({label})  |  {n_extreme} points with |z|>3",
            fontsize=11
        )
        ax.set_xlabel("|Z-Score|")
        ax.set_ylabel("Count")
        ax.legend(fontsize=10)
        plt.tight_layout()
        save(fig, folder, f"zscore_{slug(col)}.png")

    print(f"  {folder} — done")


# ─────────────────────────────────────────────
# 04_correlation
# ─────────────────────────────────────────────

def plot_correlation(df: pd.DataFrame) -> None:
    section("04_correlation")
    folder = "04_correlation"

    # Full heatmap
    corr = df[NUMERICAL_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(22, 18))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.4, annot_kws={"size": 6}, ax=ax)
    ax.set_title("Pearson Correlation — All Numerical Features", fontsize=14)
    plt.tight_layout()
    save(fig, folder, "heatmap_all_features.png")

    # Morphological heatmap
    morph_corr = df[MORPHOLOGICAL_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(morph_corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, annot_kws={"size": 10}, ax=ax)
    ax.set_title("Pearson Correlation — Morphological Features", fontsize=13)
    plt.tight_layout()
    save(fig, folder, "heatmap_morphological.png")

    # Target correlation bar
    full_corr = df[NUMERICAL_FEATURES + ["anomaly_label"]].corr()["anomaly_label"].drop("anomaly_label")
    signed = full_corr.copy()
    full_corr_abs = full_corr.abs().sort_values(ascending=False)
    bar_colors = ["#e74c3c" if signed[c] > 0 else C_BLUE for c in full_corr_abs.index]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(full_corr_abs.index, full_corr_abs.values, color=bar_colors) # type: ignore
    ax.set_title("Feature Correlation with anomaly_label (absolute Pearson r)", fontsize=13)
    ax.set_xlabel("Absolute Pearson r")
    ax.axvline(0.1, color="gray", linestyle="--", lw=1.2, label="r = 0.1")
    ax.legend(fontsize=9)
    for i, v in enumerate(full_corr_abs.values):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    save(fig, folder, "target_correlation.png")

    print("  04_correlation — done")


# ─────────────────────────────────────────────
# 05_category_analysis
# ─────────────────────────────────────────────

def plot_category_analysis(df: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    section("05_category_analysis")
    folder = "05_category_analysis"

    # Pie — anomaly label
    counts = df["anomaly_label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(counts, labels=["Normal", "Anomaly"], colors=[C_NORMAL, C_ANOMALY],
           autopct="%1.1f%%", startangle=90, textprops={"fontsize": 13},
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title("anomaly_label — Normal vs Anomaly", fontsize=13)
    plt.tight_layout()
    save(fig, folder, "anomaly_label_pie.png")

    # Bar — disease_category
    dc = df["disease_category"].value_counts()
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(dc.index, dc.values, # type: ignore
                  color=sns.color_palette("tab10", len(dc)), edgecolor="white")
    ax.set_title("Disease Category Distribution", fontsize=13)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=25)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                str(int(bar.get_height())), ha="center", fontsize=9)
    plt.tight_layout()
    save(fig, folder, "disease_category_bar.png")

    # Bar — cell_type
    ct = df["cell_type"].value_counts()
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(ct.index, ct.values, # type: ignore
                  color=sns.color_palette("husl", len(ct)), edgecolor="white")
    ax.set_title("Cell Type Distribution", fontsize=13)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=35)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4,
                str(int(bar.get_height())), ha="center", fontsize=8)
    plt.tight_layout()
    save(fig, folder, "cell_type_bar.png")

    # Grouped bar — anomaly count per disease
    pivot = df.groupby(["disease_category", "anomaly_label"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=ax, color=[C_NORMAL, C_ANOMALY], edgecolor="white", width=0.7)
    ax.set_title("Anomaly Label Count per Disease Category", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Count")
    ax.legend(["Normal (0)", "Anomaly (1)"], fontsize=10)
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    save(fig, folder, "anomaly_by_disease.png")

    # 100% stacked — anomaly rate per cell type
    pivot2 = df.groupby(["cell_type", "anomaly_label"]).size().unstack(fill_value=0)
    pivot2_pct = pivot2.div(pivot2.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(14, 6))
    pivot2_pct.plot(kind="bar", stacked=True, ax=ax,
                    color=[C_NORMAL, C_ANOMALY], edgecolor="white", width=0.75)
    ax.set_title("Anomaly Rate (%) per Cell Type", fontsize=13)
    ax.set_ylabel("Percentage (%)")
    ax.legend(["Normal (0)", "Anomaly (1)"], fontsize=10)
    ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    save(fig, folder, "anomaly_rate_by_cell_type.png")

    # One violin per morphological feature by disease (pre + post)
    for col in MORPHOLOGICAL_FEATURES:
        for tag, data in [("pre", df), ("post", df_clean)]:
            fig, ax = plt.subplots(figsize=(13, 6))
            sns.violinplot(data=data, x="disease_category", y=col, ax=ax,
                           palette="tab10", inner="quartile", linewidth=0.8)
            status = "before" if tag == "pre" else "after"
            ax.set_title(f"{col} by Disease Category  [{status} outlier removal]", fontsize=12)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=25)
            plt.tight_layout()
            save(fig, folder, f"violin_{slug(col)}_by_disease_{tag}.png")

    # Scatter circularity vs eccentricity — pre + post
    for tag, data in [("pre", df), ("post", df_clean)]:
        fig, ax = plt.subplots(figsize=(11, 7))
        for cat, group in data.groupby("disease_category"):
            ax.scatter(group["circularity"], group["eccentricity"],
                       alpha=0.35, s=18, label=cat)
        ax.axvline(0.4, color="gray", linestyle="--", lw=1.2)
        ax.axhline(0.7, color="gray", linestyle=":", lw=1.2)
        ax.set_xlabel("circularity")
        ax.set_ylabel("eccentricity")
        status = "before" if tag == "pre" else "after"
        ax.set_title(
            f"Circularity vs Eccentricity by Disease Category\n[{status} outlier removal]",
            fontsize=12
        )
        ax.legend(fontsize=8, markerscale=1.5, loc="upper left")
        plt.tight_layout()
        save(fig, folder, f"scatter_circularity_eccentricity_{tag}.png")

    # Pairplot — core morphological — pre + post
    core = ["circularity", "eccentricity", "chromatin_density", "cytoplasm_ratio", "nucleus_area_pct"]
    for tag, data in [("pre", df), ("post", df_clean)]:
        sample = data.sample(min(1000, len(data)), random_state=RANDOM_SEED)
        pp = sns.pairplot(
            sample[core + ["anomaly_label"]].astype({"anomaly_label": str}),
            hue="anomaly_label",
            palette={"0": C_NORMAL, "1": C_ANOMALY},
            plot_kws={"alpha": 0.35, "s": 14},
            diag_kind="kde"
        )
        status = "before" if tag == "pre" else "after"
        pp.fig.suptitle(
            f"Pairplot — Core Morphological Features [{status} outlier removal]",
            y=1.02, fontsize=12
        )
        save(pp.fig, folder, f"pairplot_core_morphological_{tag}.png")

    print("  05_category_analysis — done")


# ─────────────────────────────────────────────
# 06_clinical
# ─────────────────────────────────────────────

def plot_clinical(df: pd.DataFrame) -> None:
    section("06_clinical")
    folder = "06_clinical"

    df_plot = df.copy()
    df_plot["anomaly_str"] = df_plot["anomaly_label"].map({0: "Normal", 1: "Anomaly"})
    palette_anomaly = {"Normal": C_NORMAL, "Anomaly": C_ANOMALY}

    # One boxplot per clinical feature by disease_category
    for col in CLINICAL_FEATURES:
        fig, ax = plt.subplots(figsize=(13, 6))
        sns.boxplot(data=df, x="disease_category", y=col, ax=ax, palette="tab10")
        ax.set_title(f"{col} by Disease Category", fontsize=12)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
        plt.tight_layout()
        save(fig, folder, f"boxplot_{slug(col)}_by_disease.png")

    # One violin per clinical feature — Normal vs Anomaly
    for col in CLINICAL_FEATURES:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.violinplot(data=df_plot, x="anomaly_str", y=col, ax=ax,
                       palette=palette_anomaly, inner="box",
                       order=["Normal", "Anomaly"])
        ax.set_title(f"{col} — Normal vs Anomaly", fontsize=12)
        ax.set_xlabel("")
        plt.tight_layout()
        save(fig, folder, f"violin_{slug(col)}_by_anomaly.png")

    # One boxplot per RGB stain channel
    for channel, color in [("mean_r", C_ANOMALY), ("mean_g", C_NORMAL), ("mean_b", C_BLUE)]:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.boxplot(data=df_plot, x="anomaly_str", y=channel, ax=ax,
                    order=["Normal", "Anomaly"], color=color, width=0.5)
        ax.set_title(f"Stain Channel {channel} — Normal vs Anomaly", fontsize=12)
        ax.set_xlabel("")
        plt.tight_layout()
        save(fig, folder, f"boxplot_{channel}.png")

    # Demographic bars — one per field
    for col in ["patient_age_group", "patient_sex"]:
        pivot = df.groupby([col, "anomaly_label"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(9, 6))
        pivot.plot(kind="bar", ax=ax, color=[C_NORMAL, C_ANOMALY],
                   edgecolor="white", width=0.7)
        ax.set_title(f"Anomaly Count by {col}", fontsize=12)
        ax.set_ylabel("Count")
        ax.legend(["Normal", "Anomaly"], fontsize=10)
        ax.tick_params(axis="x", rotation=25)
        plt.tight_layout()
        save(fig, folder, f"bar_{slug(col)}.png")

    print("  06_clinical — done")


# ─────────────────────────────────────────────
# OUTLIER REMOVAL
# ─────────────────────────────────────────────

def apply_outlier_cap(df: pd.DataFrame) -> pd.DataFrame:
    section("Outlier Capping — IQR x1.5 Winsorization on morphological features")
    df_capped = cap_outliers_iqr(df, MORPHOLOGICAL_FEATURES, factor=1.5)
    print(f"  Rows retained    : {len(df_capped)} (all rows kept)")
    print(f"  Strategy         : clip to [Q1 - 1.5xIQR, Q3 + 1.5xIQR] per feature")
    print(f"  Sickle cells     : {(df_capped['disease_category'] == 'Sickle_Cell_Anemia').sum()} retained")
    print("\n  Capped value counts per feature:")
    for col in MORPHOLOGICAL_FEATURES:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lb, ub = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_low  = (df[col] < lb).sum()
        n_high = (df[col] > ub).sum()
        if n_low > 0 or n_high > 0:
            print(f"    {col:<25}: capped_low={n_low}  capped_high={n_high}")
    return df_capped


# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────

def print_summary(df: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    section("EDA Summary")
    vc = df["anomaly_label"].value_counts()
    print(f"""
  Raw shape      : {df.shape}
  Clean shape    : {df_clean.shape}
  Anomaly labels : Normal={vc[0]}  Anomaly={vc[1]}
  Imbalance ratio: {vc[0]/vc[1]:.2f}:1  (Normal:Anomaly)
  Disease classes: {df['disease_category'].nunique()}
  Cell types     : {df['cell_type'].nunique()}
  Missing values : {df.isnull().sum().sum()}

  → Stratified split + F1/AUC-ROC as primary metrics
  → Set scale_pos_weight = {vc[0]/vc[1]:.1f} in XGBoost
    """)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  RBC ANOMALY DETECTION — EDA")
    print("=" * 60)

    df, ref, bench = load_data()

    plot_raw(df)
    plot_outlier_analysis(df, folder="02_before_outlier_removal")

    df_clean = apply_outlier_cap(df)
    out_csv = BASE_DIR / "data/blood_cell_anomaly_clean.csv"
    df_clean.to_csv(out_csv, index=False)
    print(f"\n  Clean CSV → {out_csv}")

    plot_outlier_analysis(df_clean, folder="03_after_outlier_removal")
    plot_correlation(df)
    plot_category_analysis(df, df_clean)
    plot_clinical(df)

    print_summary(df, df_clean)

    print("\n" + "=" * 60)
    print("  EDA COMPLETE — all plots in plots/eda/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()