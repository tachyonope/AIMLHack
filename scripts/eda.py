"""Summarise and plot the training data, and check the held-out workbook's integrity."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")  # Save figures in terminals and other headless environments.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
UNITS = {
    "module_mm": "mm",
    "teeth": "count",
    "face_width_mm": "mm",
    "torque_Nm": "N·m",
    "rpm": "rev/min",
    "tensile_strength_MPa": "MPa",
    "operating_temp_C": "°C",
}
FEATURES = list(UNITS)
TARGET = "high_risk"
COLUMNS = [*FEATURES, TARGET]
CLASS_NAMES = {0: "Safer", 1: "High Risk"}
COLORS = ["#256D85", "#B94A32"]


def read_workbook(path):
    """Check the Excel archive and load the supplied sheet."""
    with ZipFile(path) as archive:
        damaged_file = archive.testzip()
        if damaged_file:
            raise ValueError(f"{path.name} has a damaged archive entry ({damaged_file}).")

    frame = pd.read_excel(path, sheet_name="Sheet1", engine="openpyxl")
    if list(frame.columns) != COLUMNS:
        raise ValueError(f"{path.name} has unexpected columns. Expected {COLUMNS}.")
    non_numeric = [name for name in COLUMNS if not pd.api.types.is_numeric_dtype(frame[name])]
    if non_numeric:
        raise ValueError(f"{path.name} has non-numeric columns ({', '.join(non_numeric)}).")
    return frame


def check_integrity(frame, expected_rows):
    """Check basic input validity within the brief's gear formula assumptions."""
    teeth = frame["teeth"]
    invalid = {
        "module_mm": frame["module_mm"].le(0),
        "teeth": (teeth < 1) | teeth.mod(1).ne(0) | (0.154 - 0.912 / teeth <= 0),
        "face_width_mm": frame["face_width_mm"].le(0),
        "torque_Nm": frame["torque_Nm"].lt(0),  # The workbook uses torque magnitude.
        "rpm": frame["rpm"].lt(0),
        "tensile_strength_MPa": frame["tensile_strength_MPa"].le(0),
        "operating_temp_C": frame["operating_temp_C"].lt(-273.15),
    }

    # Repeated inputs can represent the same design. Conflicting labels need review.
    label_counts = frame.groupby(FEATURES, dropna=False)[TARGET].nunique()
    return {
        "rows": len(frame),
        "expected_rows": expected_rows,
        "columns": list(frame.columns),
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing_values": frame.isna().sum().to_dict(),
        "infinite_values": np.isinf(frame).sum().to_dict(),
        "duplicate_rows_beyond_first": int(frame.duplicated().sum()),
        "duplicate_feature_rows_beyond_first": int(frame.duplicated(FEATURES).sum()),
        "distinct_feature_sets_with_conflicting_labels": int(label_counts.gt(1).sum()),
        "physically_invalid_values": {
            name: int((mask & np.isfinite(frame[name])).sum()) for name, mask in invalid.items()
        },
        "invalid_labels": int((frame[TARGET].notna() & ~frame[TARGET].isin(CLASS_NAMES)).sum()),
    }


def describe_training(train, output_dir):
    """Write descriptive statistics and count outliers using Tukey's IQR fences."""
    features = train[FEATURES]
    summary = features.describe().T
    summary.insert(0, "unit", pd.Series(UNITS))
    summary["skewness"] = features.skew()
    iqr = summary["75%"] - summary["25%"]
    summary["iqr"] = iqr
    summary["lower_fence"] = summary["25%"] - 1.5 * iqr
    summary["upper_fence"] = summary["75%"] + 1.5 * iqr
    outliers = features.lt(summary["lower_fence"]) | features.gt(summary["upper_fence"])
    summary["iqr_outliers"] = outliers.sum()
    summary.to_csv(output_dir / "training_feature_summary.csv", index_label="feature")

    by_class = train.groupby(TARGET)[FEATURES].agg(["mean", "median", "std"])
    by_class.T.to_csv(output_dir / "training_features_by_class.csv", index_label=["feature", "statistic"])

    counts = train[TARGET].value_counts().reindex(CLASS_NAMES, fill_value=0)
    class_summary = pd.DataFrame({
        "class_name": pd.Series(CLASS_NAMES),
        "count": counts,
        "percent": 100 * counts / len(train),
    })
    class_summary.to_csv(output_dir / "training_class_distribution.csv", index_label=TARGET)

    correlations = {}
    for method in ("pearson", "spearman"):
        correlations[method] = train.corr(method=method)
        correlations[method].to_csv(output_dir / f"training_correlations_{method}.csv")
    return counts, correlations


def explore_features(train, output_dir):
    """Compare input-only feature candidates with the original training labels."""
    candidates = train[FEATURES].copy()
    for name in FEATURES:
        # A log is defined only for positive values. Keep the training inputs intact.
        candidates[f"log_{name}"] = np.log(train[name].where(train[name] > 0))

    # Competition formulas for a spur gear. Convert torque from N·m to N·mm.
    candidates["pitch_diameter_mm"] = train["module_mm"] * train["teeth"]
    candidates["tangential_load_N"] = 2000 * train["torque_Nm"] / candidates["pitch_diameter_mm"]
    candidates["lewis_factor"] = 0.154 - 0.912 / train["teeth"]
    section_factor = train["face_width_mm"] * train["module_mm"] * candidates["lewis_factor"]
    candidates["bending_stress_MPa"] = candidates["tangential_load_N"] / section_factor
    candidates["speed_factor"] = 1 + 0.00005 * (train["rpm"] - 500)
    candidates["temperature_factor"] = 1 + 0.0015 * (train["operating_temp_C"] - 40).clip(lower=0)
    candidates["effective_stress_MPa"] = (
        candidates["bending_stress_MPa"] * candidates["speed_factor"] * candidates["temperature_factor"]
    )
    candidates["allowable_stress_MPa"] = train["tensile_strength_MPa"] / 2.5
    ratio = candidates["effective_stress_MPa"] / candidates["allowable_stress_MPa"]
    candidates["stress_ratio"] = ratio
    candidates["log_stress_ratio"] = np.log(ratio.where(ratio > 0))

    association = pd.DataFrame({
        "non_missing": candidates.count(),
        "skewness": candidates.skew(),
        "pearson_with_high_risk": candidates.corrwith(train[TARGET], method="pearson"),
        "spearman_with_high_risk": candidates.corrwith(train[TARGET], method="spearman"),
        "median_safer": candidates.loc[train[TARGET].eq(0)].median(),
        "median_high_risk": candidates.loc[train[TARGET].eq(1)].median(),
    })
    association.to_csv(output_dir / "training_feature_candidates.csv", index_label="feature")

    # This deterministic rule is a diagnostic from the brief. Labels stay untouched.
    formula_class = ratio.gt(1).astype(int)
    disagreements = formula_class.ne(train[TARGET])
    comparison = pd.crosstab(train[TARGET], formula_class, rownames=[TARGET], colnames=["formula_class"])
    comparison.reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_csv(
        output_dir / "training_formula_agreement.csv"
    )
    return {
        "formula_agreements": int((~disagreements).sum()),
        "formula_disagreements": int(disagreements.sum()),
        "disagreement_ratio_min": float(ratio[disagreements].min()) if disagreements.any() else None,
        "disagreement_ratio_max": float(ratio[disagreements].max()) if disagreements.any() else None,
    }


def save_figure(fig, path):
    """Write the figure and release it before creating the next one."""
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_plots(train, counts, correlations, output_dir):
    """Plot raw training inputs and their relationships with the labels."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(list(CLASS_NAMES.values()), counts, color=COLORS)
    ax.bar_label(bars, padding=3)
    ax.set(ylim=(0, counts.max() * 1.15), ylabel="Gear designs", title="Training class distribution")
    save_figure(fig, output_dir / "class_distribution.png")

    fig_hist, hist_axes = plt.subplots(3, 3, figsize=(13, 9), layout="constrained")
    fig_box, box_axes = plt.subplots(3, 3, figsize=(13, 9), layout="constrained")
    class_labels = train[TARGET].map(CLASS_NAMES)
    for feature, hist_ax, box_ax in zip(FEATURES, hist_axes.flat, box_axes.flat):
        title = f"{feature} ({UNITS[feature]})"
        sns.histplot(x=train[feature], bins=16, color=COLORS[0], ax=hist_ax)
        hist_ax.set(title=title, xlabel="", ylabel="Count")
        sns.boxplot(
            x=class_labels, y=train[feature], hue=class_labels,
            order=list(CLASS_NAMES.values()), hue_order=list(CLASS_NAMES.values()),
            palette=COLORS, legend=False, ax=box_ax,
        )
        box_ax.set(title=title, xlabel="", ylabel="")
    for ax in [*hist_axes.flat[len(FEATURES):], *box_axes.flat[len(FEATURES):]]:
        ax.set_visible(False)
    fig_hist.suptitle("Training feature distributions")
    fig_box.suptitle("Training feature values by class")
    save_figure(fig_hist, output_dir / "feature_histograms.png")
    save_figure(fig_box, output_dir / "feature_boxplots_by_class.png")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    for ax, (method, matrix) in zip(axes, correlations.items()):
        sns.heatmap(
            matrix, ax=ax, vmin=-1, vmax=1, center=0, cmap="vlag",
            annot=True, fmt=".2f", square=True, cbar=False,
        )
        ax.set_title(f"{method.title()} correlation")
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    fig.suptitle("Training correlations")
    save_figure(fig, output_dir / "correlation_heatmaps.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/eda")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = read_workbook(args.data_dir / "train.xlsx")
    test = read_workbook(args.data_dir / "test.xlsx")
    integrity = {"train": check_integrity(train, 480), "test": check_integrity(test, 120)}
    integrity["matching_dtypes"] = train.dtypes.equals(test.dtypes)
    distinct_train = train[FEATURES].drop_duplicates()
    distinct_test = test[FEATURES].drop_duplicates()
    integrity["shared_distinct_feature_rows"] = len(distinct_train.merge(distinct_test, on=FEATURES))
    with (args.output_dir / "dataset_integrity.json").open("w", encoding="utf-8") as file:
        json.dump(integrity, file, indent=2)
        file.write("\n")

    # Surface integrity issues before running calculations that assume valid rows.
    for split in ("train", "test"):
        checks = integrity[split]
        invalid_cells = sum(
            sum(checks[key].values())
            for key in ("missing_values", "infinite_values", "physically_invalid_values")
        )
        if checks["rows"] != checks["expected_rows"] or invalid_cells or checks["invalid_labels"]:
            raise ValueError(f"Review {split} integrity in dataset_integrity.json before running EDA.")

    counts, correlations = describe_training(train, args.output_dir)
    diagnostics = explore_features(train, args.output_dir)
    make_plots(train, counts, correlations, args.output_dir)
    print(f"Training rows analysed: {len(train)}. Held-out rows checked: {len(test)}.")
    print(f"Training formula disagrees with {diagnostics['formula_disagreements']} original labels.")
    if diagnostics["formula_disagreements"]:
        minimum = diagnostics["disagreement_ratio_min"]
        maximum = diagnostics["disagreement_ratio_max"]
        print(f"Stress ratio on disagreement rows: {minimum:.4f} to {maximum:.4f}.")
    print(f"Tables and figures saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
