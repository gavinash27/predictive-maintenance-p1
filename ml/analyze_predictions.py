
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
UPLOAD_DIR = PROJECT_ROOT / "data" / "inference" / "uploads"
PREDICTION_DIR = PROJECT_ROOT / "data" / "inference" / "predictions"

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
PREPROCESSOR_DIR = PROJECT_ROOT / "models" / "preprocessors"

REPORT_DIR = PROJECT_ROOT / "docs" / "analysis_reports"


def discover_datasets():

    datasets = []

    if not PROCESSED_DIR.exists():
        return datasets

    for dataset_dir in PROCESSED_DIR.iterdir():

        if not dataset_dir.is_dir():
            continue

        metadata_file = (
            dataset_dir / "preprocessing_metadata.json"
        )

        threshold_file = (
            MODEL_DIR /
            f"{dataset_dir.name}_threshold_metadata.json"
        )

        if metadata_file.exists() and threshold_file.exists():
            datasets.append(dataset_dir.name)

    return sorted(datasets)


def load_metadata(dataset_name):

    metadata_file = (
        PROCESSED_DIR /
        dataset_name /
        "preprocessing_metadata.json"
    )

    threshold_file = (
        MODEL_DIR /
        f"{dataset_name}_threshold_metadata.json"
    )

    with open(metadata_file, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    with open(threshold_file, "r", encoding="utf-8") as file:
        threshold_metadata = json.load(file)

    model_file = (
        MODEL_DIR /
        threshold_metadata["best_model_file"]
    )

    preprocessor_file = (
        PREPROCESSOR_DIR /
        f"{dataset_name}_preprocessor.joblib"
    )

    model = joblib.load(model_file)
    preprocessor = joblib.load(preprocessor_file)

    return metadata, model, preprocessor, threshold_metadata


def read_source_dataset(input_file, dataset_name):

    if dataset_name.lower().startswith("aps_failure"):

        return pd.read_csv(
            input_file,
            skiprows=20,
            na_values=["na", "NA", "NaN"],
            low_memory=False
        )

    return pd.read_csv(
        input_file,
        low_memory=False
    )


def discover_prediction_files(dataset_name):

    if not PREDICTION_DIR.exists():
        return []

    files = list(
        PREDICTION_DIR.glob(
            f"{dataset_name}_predictions_*.csv"
        )
    )

    return sorted(
        files,
        key=lambda file: file.stat().st_mtime,
        reverse=True
    )


def select_prediction_file(dataset_name):

    files = discover_prediction_files(dataset_name)

    if not files:
        raise FileNotFoundError(
            f"No prediction files found for {dataset_name}."
        )

    print("\nAVAILABLE PREDICTION FILES")

    for index, file in enumerate(files, start=1):
        print(f"{index}. {file.name}")

    try:
        selection = int(
            input("\nSelect prediction file number: ")
        )
    except ValueError:
        raise ValueError(
            "Please enter a valid prediction file number."
        )

    if selection < 1 or selection > len(files):
        raise ValueError("Invalid prediction file selection.")

    return files[selection - 1]


def is_positive_label(value, positive_label):

    if pd.isna(value):
        return False

    actual = str(value).strip()
    expected = str(positive_label).strip()

    if actual == expected:
        return True

    try:
        return float(actual) == float(expected)
    except (ValueError, TypeError):
        return False


def calculate_metrics(actual, predicted, probabilities):

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    metrics = {
        "total_records": int(len(actual)),
        "actual_normal": int((actual == 0).sum()),
        "actual_failure": int((actual == 1).sum()),
        "predicted_normal": int((predicted == 0).sum()),
        "predicted_failure": int((predicted == 1).sum()),
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision": float(
            precision_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                actual,
                predicted,
                zero_division=0
            )
        ),
        "f2_score": float(
            fbeta_score(
                actual,
                predicted,
                beta=2,
                zero_division=0
            )
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }

    if len(np.unique(actual)) == 2:

        metrics["pr_auc"] = float(
            average_precision_score(
                actual,
                probabilities
            )
        )

        metrics["roc_auc"] = float(
            roc_auc_score(
                actual,
                probabilities
            )
        )

    else:

        metrics["pr_auc"] = None
        metrics["roc_auc"] = None

    return metrics, matrix


def generate_feature_importance(model, preprocessor):

    if not hasattr(model, "feature_importances_"):
        print(
            "\nFeature importance is not supported "
            "by the selected model."
        )
        return pd.DataFrame()

    importance_values = model.feature_importances_

    try:
        feature_names = (
            preprocessor.get_feature_names_out()
        )
    except Exception:
        feature_names = [
            f"Feature_{index + 1}"
            for index in range(len(importance_values))
        ]

    if len(feature_names) != len(importance_values):

        feature_names = [
            f"Feature_{index + 1}"
            for index in range(len(importance_values))
        ]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df.insert(
        0,
        "Rank",
        range(1, len(importance_df) + 1)
    )

    return importance_df


def save_analysis(
    dataset_name,
    metrics,
    matrix,
    report,
    importance_df,
    threshold
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    report_data = {
        "dataset": dataset_name,
        "analysis_timestamp": timestamp,
        "threshold": threshold,
        "evaluation_metrics": metrics,
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }

    json_file = (
        REPORT_DIR /
        f"{dataset_name}_analysis_{timestamp}.json"
    )

    with open(
        json_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report_data,
            file,
            indent=4
        )

    matrix_file = (
        REPORT_DIR /
        f"{dataset_name}_confusion_matrix_{timestamp}.csv"
    )

    pd.DataFrame(
        matrix,
        index=["Actual_Normal", "Actual_Failure"],
        columns=["Predicted_Normal", "Predicted_Failure"]
    ).to_csv(matrix_file)

    importance_file = None

    if not importance_df.empty:

        importance_file = (
            REPORT_DIR /
            f"{dataset_name}_feature_importance_{timestamp}.csv"
        )

        importance_df.to_csv(
            importance_file,
            index=False
        )

    return json_file, matrix_file, importance_file


def main():

    print("\n" + "=" * 70)
    print("GENERIC PREDICTION ANALYSIS ENGINE")
    print("=" * 70)

    available_datasets = discover_datasets()

    if not available_datasets:
        raise RuntimeError(
            "No processed datasets with threshold metadata found."
        )

    print("\nAVAILABLE DATASETS")

    for index, dataset_name in enumerate(
        available_datasets,
        start=1
    ):
        print(f"{index}. {dataset_name}")

    try:
        selection = int(
            input("\nSelect dataset number: ")
        )
    except ValueError:
        raise ValueError(
            "Please enter a valid dataset number."
        )

    if selection < 1 or selection > len(available_datasets):
        raise ValueError("Invalid dataset selection.")

    dataset_name = available_datasets[selection - 1]

    input_filename = input(
        "\nEnter original input CSV filename: "
    ).strip().strip('"')

    if not input_filename:
        raise ValueError("Input filename cannot be empty.")

    input_file = Path(input_filename)

    if not input_file.is_absolute():
        input_file = UPLOAD_DIR / input_file

    if not input_file.exists():
        raise FileNotFoundError(
            f"Original input dataset not found: {input_file}"
        )

    prediction_file = select_prediction_file(dataset_name)

    print("\nLoading dataset configuration...")

    (
        metadata,
        model,
        preprocessor,
        threshold_metadata
    ) = load_metadata(dataset_name)

    target_column = metadata["target_column"]

    positive_label = metadata["positive_failure_label"]

    threshold = float(
        threshold_metadata["optimized_threshold"]
    )

    print(f"Dataset: {dataset_name}")
    print(f"Model: {model.__class__.__name__}")
    print(f"Target column: {target_column}")
    print(f"Threshold: {threshold}")

    print("\nReading original dataset...")

    source_df = read_source_dataset(
        input_file,
        dataset_name
    )

    if target_column not in source_df.columns:
        raise ValueError(
            f"Target column '{target_column}' "
            "was not found in the original dataset. "
            "Actual-versus-predicted analysis requires "
            "ground-truth labels."
        )

    print("Reading prediction results...")

    prediction_df = pd.read_csv(prediction_file)

    required_prediction_columns = [
        "Source_Row",
        "Failure_Probability",
        "Predicted_Status"
    ]

    for column in required_prediction_columns:

        if column not in prediction_df.columns:
            raise ValueError(
                f"Prediction file is missing column: {column}"
            )

    source_rows = pd.to_numeric(
        prediction_df["Source_Row"],
        errors="raise"
    ).astype(int)

    if (
        (source_rows < 1).any()
        or (source_rows > len(source_df)).any()
    ):
        raise ValueError(
            "Prediction row references do not match "
            "the original input dataset."
        )

    if source_rows.duplicated().any():
        raise ValueError(
            "Duplicate Source_Row values found in prediction file."
        )

    actual_labels = source_df.iloc[
        source_rows.to_numpy() - 1
    ][target_column].reset_index(drop=True)

    predicted_labels = (
        prediction_df["Predicted_Status"]
        .astype(str)
        .str.upper()
        .reset_index(drop=True)
    )

    probabilities = pd.to_numeric(
        prediction_df["Failure_Probability"],
        errors="raise"
    ).to_numpy()

    valid_mask = actual_labels.notna().to_numpy()

    actual_labels = actual_labels[valid_mask]

    predicted_labels = predicted_labels[valid_mask]

    probabilities = probabilities[valid_mask]

    actual_binary = np.array([
        int(
            is_positive_label(
                value,
                positive_label
            )
        )
        for value in actual_labels
    ])

    predicted_binary = np.array([
        1 if value == "FAILURE" else 0
        for value in predicted_labels
    ])

    if not set(predicted_labels.unique()).issubset(
        {"NORMAL", "FAILURE"}
    ):
        raise ValueError(
            "Prediction file contains invalid status values."
        )

    print("\nCalculating evaluation metrics...")

    metrics, matrix = calculate_metrics(
        actual_binary,
        predicted_binary,
        probabilities
    )

    report = classification_report(
        actual_binary,
        predicted_binary,
        labels=[0, 1],
        target_names=["NORMAL", "FAILURE"],
        output_dict=True,
        zero_division=0
    )

    print("\nGenerating feature importance...")

    importance_df = generate_feature_importance(
        model,
        preprocessor
    )

    json_file, matrix_file, importance_file = save_analysis(
        dataset_name,
        metrics,
        matrix,
        report,
        importance_df,
        threshold
    )

    print("\n" + "=" * 70)
    print("PREDICTION ANALYSIS SUMMARY")
    print("=" * 70)

    print(f"Dataset             : {dataset_name}")
    print(f"Evaluated records   : {metrics['total_records']}")

    print(f"Accuracy            : {metrics['accuracy']:.4f}")
    print(f"Precision           : {metrics['precision']:.4f}")
    print(f"Recall              : {metrics['recall']:.4f}")
    print(f"F1 Score            : {metrics['f1_score']:.4f}")
    print(f"F2 Score            : {metrics['f2_score']:.4f}")
    print(f"PR-AUC              : {metrics['pr_auc']}")
    print(f"ROC-AUC             : {metrics['roc_auc']}")

    print("\nCONFUSION MATRIX")

    print(
        "                  Predicted Normal  Predicted Failure"
    )

    print(
        f"Actual Normal      {matrix[0][0]:>10} "
        f"{matrix[0][1]:>18}"
    )

    print(
        f"Actual Failure     {matrix[1][0]:>10} "
        f"{matrix[1][1]:>18}"
    )

    print("\nFEATURE IMPORTANCE - TOP 10")

    if importance_df.empty:

        print("Feature importance unavailable.")

    else:

        print(
            importance_df.head(10).to_string(
                index=False
            )
        )

    print("\nREPORTS SAVED")

    print(f"Analysis report    : {json_file}")
    print(f"Confusion matrix   : {matrix_file}")

    if importance_file:
        print(f"Feature importance : {importance_file}")

    print("\n" + "=" * 70)
    print("PREDICTION ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nANALYSIS FAILED")
        print(f"Reason: {error}")
