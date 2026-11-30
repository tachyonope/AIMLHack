"""Compare, evaluate, or export the educational Gear Safety Classifier."""

import argparse
from hashlib import sha256
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory

import joblib
import matplotlib

matplotlib.use("Agg")  # Save the plot without opening a window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix,
    f1_score, make_scorer, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gear_ml import (
    CLASS_LABELS, DEFAULT_MODEL_PATH, EDUCATIONAL_NOTICE, FEATURE_COLUMNS, TARGET_COLUMN,
    high_risk_probabilities, load_model, predict_risk, prepare_features,
)


ROOT = Path(__file__).resolve().parents[1]
TRAINING_PATH = ROOT / "data/raw/train.xlsx"
TEST_PATH = ROOT / "data/raw/test.xlsx"
FINAL_EVALUATION_DIR = ROOT / "reports/final_evaluation"
RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLDS = (0.50, 0.40, 0.30, 0.20)
FINAL_THRESHOLD = 0.30


def load_labelled_data(path, expected_rows):
    """Read a workbook and return its original inputs and labels."""
    data = pd.read_excel(path, sheet_name="Sheet1", engine="openpyxl")
    if list(data.columns) != [*FEATURE_COLUMNS, TARGET_COLUMN] or len(data) != expected_rows:
        raise ValueError(f"{path.name} must have the official schema and {expected_rows} designs.")

    labels = data[TARGET_COLUMN]
    if not is_numeric_dtype(labels) or is_bool_dtype(labels) or not labels.isin([0, 1]).all():
        raise ValueError(f"high_risk in {path.name} must contain only numeric 0 and 1 labels.")
    return data[FEATURE_COLUMNS], labels


def load_training_data():
    """Read the training workbook and check it is suitable for cross-validation."""
    inputs, labels = load_labelled_data(TRAINING_PATH, expected_rows=480)
    if (labels.value_counts().reindex([0, 1], fill_value=0) < N_SPLITS).any():
        raise ValueError("Each class must contain at least five designs.")
    if inputs.duplicated().any():
        raise ValueError("Review repeated designs before cross-validation.")

    return inputs, labels


def training_folds(inputs, labels):
    """Use the same row order and stratified splits in both comparisons."""
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(inputs, labels))


def make_random_forest():
    """Build the approved Random Forest with its original baseline settings."""
    return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)


def fit_final_model(train_inputs, train_labels):
    """Fit the frozen Random Forest on all original training rows."""
    features = prepare_features(train_inputs, include_log_stress_ratio=True)
    return make_random_forest().fit(features, train_labels)


def compare_models(inputs, labels):
    """Score both estimators on the two feature sets using exactly the same folds."""
    folds = training_folds(inputs, labels)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }
    models = {
        # The scaler sees only the training portion when each fold's pipeline is fitted.
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "Random Forest": make_random_forest(),
    }

    results = []
    # Placing raw first and Logistic Regression first implements the spec's tie-break.
    for feature_set, add_log_ratio in (("Raw", False), ("Raw + log stress ratio", True)):
        features = prepare_features(inputs, include_log_stress_ratio=add_log_ratio)
        for model_name, model in models.items():
            # cross_validate clones the estimator for every fold.
            scores = cross_validate(model, features, labels, cv=folds, scoring=scoring, error_score="raise")
            accuracy = scores["test_accuracy"]
            row = {
                "model": model_name,
                "feature_set": feature_set,
                "mean_accuracy": accuracy.mean(),
                "accuracy_std": accuracy.std(ddof=0),
                "mean_precision": scores["test_precision"].mean(),
                "mean_recall": scores["test_recall"].mean(),
                "mean_f1": scores["test_f1"].mean(),
            }
            for fold_number, value in enumerate(accuracy, start=1):
                row[f"fold_{fold_number}_accuracy"] = value
            results.append(row)

    return pd.DataFrame(results)


def validation_fold_numbers(folds, row_count):
    """Assign each row to exactly one validation fold and check for overlap."""
    fold_numbers = np.zeros(row_count, dtype=int)
    validation_counts = np.zeros(row_count, dtype=int)
    for fold_number, (train_rows, validation_rows) in enumerate(folds, start=1):
        if np.intersect1d(train_rows, validation_rows).size:
            raise ValueError(f"Fold {fold_number} has rows in both training and validation.")
        fold_numbers[validation_rows] = fold_number
        # add.at counts repeated indices too, so it catches duplicates within a fold.
        np.add.at(validation_counts, validation_rows, 1)

    if not (validation_counts == 1).all():
        raise ValueError("Each row must appear exactly once in validation.")
    return fold_numbers


def out_of_fold_predictions(inputs, labels):
    """Predict each training row with the forest fitted on its other four folds."""
    features = prepare_features(inputs, include_log_stress_ratio=True)
    folds = training_folds(inputs, labels)
    fold_numbers = validation_fold_numbers(folds, len(inputs))
    # cross_val_predict restores original row order. Classes are sorted as 0, 1.
    probabilities = cross_val_predict(
        make_random_forest(), features, labels, cv=folds, method="predict_proba"
    )[:, 1]
    if not (np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Every training row must have a probability between 0 and 1.")

    return pd.DataFrame({
        "worksheet_row": np.arange(2, len(inputs) + 2),  # Excel row 1 contains the header.
        "validation_fold": fold_numbers,
        TARGET_COLUMN: labels.to_numpy(),
        "high_risk_probability": probabilities,
    })


def prediction_metrics(labels, predictions):
    """Summarise binary predictions with High Risk as the positive class."""
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
    }


def compare_thresholds(labels, probabilities):
    """Calculate metrics across all out-of-fold predictions at each threshold."""
    rows = []
    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)
        rows.append({"threshold": threshold, **prediction_metrics(labels, predictions)})
    return pd.DataFrame(rows)


def recommend_threshold(results):
    """Prefer fewer misses, then fewer false alarms, then the higher threshold."""
    ranked = results.sort_values(
        ["false_negatives", "false_positives", "threshold"],
        ascending=[True, True, False],
    )
    return float(ranked.iloc[0]["threshold"])


def plot_threshold_comparison(results, path):
    """Show how the two types of mistakes change with the cutoff."""
    positions = np.arange(len(results))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    misses = ax.bar(
        positions - width / 2, results["false_negatives"], width,
        label="Missed High Risk", color="#B94A32",
    )
    false_alarms = ax.bar(
        positions + width / 2, results["false_positives"], width,
        label="False alarms", color="#256D85",
    )
    ax.bar_label(misses, padding=3)
    ax.bar_label(false_alarms, padding=3)
    ax.set_xticks(positions, [f"{threshold:.2f}" for threshold in results["threshold"]])
    ax.set(xlabel="High Risk threshold", ylabel="Number of designs",
           title="Threshold comparison on training-fold predictions")
    ax.margins(y=0.18)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_threshold_comparison(inputs, labels):
    """Save training-only predictions and the approved threshold comparison."""
    predictions = out_of_fold_predictions(inputs, labels)
    results = compare_thresholds(predictions[TARGET_COLUMN], predictions["high_risk_probability"])
    threshold = recommend_threshold(results)
    output_dir = ROOT / "reports/threshold_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "out_of_fold_probabilities.csv", index=False)
    results.to_csv(output_dir / "threshold_comparison.csv", index=False)
    plot_threshold_comparison(results, output_dir / "threshold_comparison.png")

    print(f"Verified one out-of-fold probability for each of {len(predictions)} training designs.")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Recommended threshold: {threshold:.2f}")
    print(EDUCATIONAL_NOTICE)


def plot_comparison(results, path):
    """Plot mean accuracy and one standard deviation across the five folds."""
    labels = results["model"] + " · " + results["feature_set"]
    positions = range(len(results))
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.barh(positions, results["mean_accuracy"], color="#72A6BA", alpha=0.8)
    ax.errorbar(
        results["mean_accuracy"], positions, xerr=results["accuracy_std"],
        fmt="none", ecolor="#263E4A", capsize=4,
    )
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.02), xlabel="Mean accuracy (error bars show ±1 fold SD)",
           title="Stratified five-fold training comparison")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_final_confusion_matrix(labels, predictions, path):
    """Plot test-set counts with actual labels on rows and predictions on columns."""
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    display = ConfusionMatrixDisplay(matrix, display_labels=list(CLASS_LABELS.values()))
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(
        title=f"Held-out test confusion matrix (threshold {FINAL_THRESHOLD:.2f})",
        xlabel="Predicted class",
        ylabel="Actual class",
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_feature_importance(model, output_dir):
    """Save the forest's impurity-based feature ranking."""
    importance = pd.DataFrame({
        "feature": model.feature_names_in_,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh(importance["feature"], importance["importance"], color="#256D85")
    ax.invert_yaxis()
    ax.set(
        title="Random Forest feature importance",
        xlabel="Normalized decrease in impurity",
    )
    fig.savefig(output_dir / "feature_importance.png", dpi=160)
    plt.close(fig)


def run_final_evaluation(train_inputs, train_labels):
    """Fit the frozen configuration on all training rows and evaluate the holdout."""
    model = fit_final_model(train_inputs, train_labels)

    # Load the holdout only after fitting. Its labels are used only for evaluation.
    test_inputs, test_labels = load_labelled_data(TEST_PATH, expected_rows=120)
    test_features = prepare_features(test_inputs, include_log_stress_ratio=True)
    probabilities = high_risk_probabilities(model, test_features)
    predictions = (probabilities >= FINAL_THRESHOLD).astype(int)

    output_dir = FINAL_EVALUATION_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "dataset": "held-out test",
        "rows": len(test_labels),
        "threshold": FINAL_THRESHOLD,
        **prediction_metrics(test_labels, predictions),
    }
    pd.DataFrame([metrics]).to_csv(output_dir / "test_metrics.csv", index=False)
    pd.DataFrame({
        "worksheet_row": np.arange(2, len(test_labels) + 2),
        TARGET_COLUMN: test_labels.to_numpy(),
        "high_risk_probability": probabilities,
        "predicted_class": predictions,
        "predicted_label": pd.Series(predictions).map(CLASS_LABELS),
    }).to_csv(output_dir / "test_predictions.csv", index=False)

    scores = classification_report(
        test_labels, predictions, labels=[0, 1], target_names=list(CLASS_LABELS.values()),
        digits=4, zero_division=0,
    )
    report = (
        f"Held-out test classification report ({len(test_labels)} designs)\n"
        f"Random Forest with {model.n_estimators} trees and random_state={model.random_state}\n"
        "Features: seven raw inputs plus log stress ratio\n"
        f"High Risk rule: class-1 probability >= {FINAL_THRESHOLD:.2f}\n\n"
        f"{scores}\n{EDUCATIONAL_NOTICE}\n"
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_final_confusion_matrix(test_labels, predictions, output_dir / "confusion_matrix.png")
    save_feature_importance(model, output_dir)
    print(report)
    print(f"Saved final evaluation to {output_dir}")


def verify_export(bundle):
    """Check the reloaded dashboard interface against the recorded holdout results."""
    inputs, labels = load_labelled_data(TEST_PATH, expected_rows=120)
    recorded = pd.read_csv(
        FINAL_EVALUATION_DIR / "test_predictions.csv", dtype={"high_risk_probability": str}
    )
    recorded_probabilities = recorded["high_risk_probability"].map(float)
    np.testing.assert_array_equal(recorded["worksheet_row"], np.arange(2, len(inputs) + 2))
    np.testing.assert_array_equal(recorded[TARGET_COLUMN], labels)

    # Exercise the single-gear interface that Member 3 will call.
    predictions = pd.DataFrame([
        predict_risk(gear, bundle) for gear in inputs.to_dict(orient="records")
    ])
    np.testing.assert_array_equal(predictions["predicted_class"], recorded["predicted_class"])
    np.testing.assert_array_equal(predictions["class_label"], recorded["predicted_label"])
    np.testing.assert_array_equal(predictions["threshold"], np.full(len(inputs), FINAL_THRESHOLD))
    np.testing.assert_allclose(
        predictions["high_risk_probability"], recorded_probabilities,
        rtol=0, atol=1e-12,
    )
    max_difference = (predictions["high_risk_probability"] - recorded_probabilities).abs().max()
    print(f"Verified {len(predictions)} reloaded predictions. Max probability difference: {max_difference:.3g}.")


def export_final_model(train_inputs, train_labels, path=DEFAULT_MODEL_PATH):
    """Reproduce and save the approved model after verifying its predictions."""
    model = fit_final_model(train_inputs, train_labels)
    bundle = {
        "estimator": model,
        "include_log_stress_ratio": True,
        "threshold": FINAL_THRESHOLD,
        "feature_names": model.feature_names_in_.tolist(),
        "model_parameters": model.get_params(),
        "metadata": {
            "model": type(model).__name__,
            "target": TARGET_COLUMN,
            "positive_class": 1,
            "class_labels": CLASS_LABELS.copy(),
            "threshold_comparison": ">=",
            "training_rows": len(train_labels),
            "training_workbook_sha256": sha256(TRAINING_PATH.read_bytes()).hexdigest(),
            "python_version": python_version(),
            "scikit_learn_version": sklearn_version,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "joblib_version": joblib.__version__,
            "educational_notice": EDUCATIONAL_NOTICE,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # Leave any existing export in place until the candidate passes verification.
    with TemporaryDirectory(dir=path.parent) as temporary_directory:
        candidate = Path(temporary_directory) / path.name
        joblib.dump(bundle, candidate, compress=3)
        verify_export(load_model(candidate))
        candidate.replace(path)

    print(f"Saved {path} ({path.stat().st_size:,} bytes).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--thresholds", action="store_true", help="Run the threshold comparison.")
    modes.add_argument("--final-evaluation", action="store_true", help="Evaluate the frozen model.")
    modes.add_argument("--export", action="store_true", help="Export and verify the frozen model.")
    args = parser.parse_args()
    inputs, labels = load_training_data()
    if args.export:
        export_final_model(inputs, labels)
        return
    if args.final_evaluation:
        run_final_evaluation(inputs, labels)
        return
    if args.thresholds:
        run_threshold_comparison(inputs, labels)
        return

    results = compare_models(inputs, labels)
    output_dir = ROOT / "reports/model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "model_comparison.csv", index=False)
    plot_comparison(results, output_dir / "model_comparison.png")

    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    best = results.loc[results["mean_accuracy"].idxmax()]
    print(f"Recommended configuration: {best['model']} with {best['feature_set']}")
    print(EDUCATIONAL_NOTICE)


if __name__ == "__main__":
    main()
