import json
import warnings
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "trained"
PREPROCESSOR_DIR = ROOT / "models" / "preprocessors"
PREDICTION_DIR = ROOT / "data" / "inference" / "predictions"
REPORT_DIR = ROOT / "docs" / "analysis_reports"

MAX_GLOBAL_SAMPLES = 300
MAX_LOCAL_FAILURES = 300
TOP_FEATURES = 10
TOP_DRIVERS = 5


def discover_datasets():
    return sorted(
        path.name
        for path in PROCESSED_DIR.iterdir()
        if path.is_dir()
        and (MODEL_DIR / f"{path.name}_best_model.joblib").exists()
        and (PREPROCESSOR_DIR / f"{path.name}_preprocessor.joblib").exists()
    )


def select_dataset(datasets):
    print("\nAVAILABLE DATASETS")

    for index, name in enumerate(datasets, 1):
        print(f"{index}. {name}")

    while True:
        try:
            choice = int(input("\nSelect dataset number: "))
            if 1 <= choice <= len(datasets):
                return datasets[choice - 1]
        except ValueError:
            pass

        print("Invalid selection. Try again.")


def select_prediction_file(dataset):
    files = sorted(
        PREDICTION_DIR.glob(f"{dataset}_predictions_*.csv")
    )

    if not files:
        raise FileNotFoundError(
            f"No prediction files found for {dataset}"
        )

    print("\nAVAILABLE PREDICTION FILES")

    for index, file in enumerate(files, 1):
        print(f"{index}. {file.name}")

    while True:
        try:
            choice = int(input("\nSelect prediction file number: "))
            if 1 <= choice <= len(files):
                return files[choice - 1]
        except ValueError:
            pass

        print("Invalid selection. Try again.")


def load_configuration(dataset):
    metadata_path = (
        PROCESSED_DIR / dataset / "preprocessing_metadata.json"
    )

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    model_path = MODEL_DIR / f"{dataset}_best_model.joblib"
    preprocessor_path = (
        PREPROCESSOR_DIR / f"{dataset}_preprocessor.joblib"
    )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    return metadata, model, preprocessor


def get_feature_names(preprocessor, transformed):
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        names = [
            f"feature_{index}"
            for index in range(transformed.shape[1])
        ]

    if len(names) != transformed.shape[1]:
        names = [
            f"feature_{index}"
            for index in range(transformed.shape[1])
        ]

    return names


def normalize_shap_values(values):
    if isinstance(values, list):
        values = values[-1]

    values = np.asarray(values)

    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        else:
            values = values[:, :, -1]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    return values


def explain_dataset(dataset, prediction_file):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\nLoading dataset configuration...")

    metadata, model, preprocessor = load_configuration(dataset)

    features = metadata["original_features"]
    threshold = float(
        json.load(
            open(
                MODEL_DIR / f"{dataset}_threshold_metadata.json",
                encoding="utf-8"
            )
        )["optimized_threshold"]
    )

    print(f"Dataset: {dataset}")
    print(f"Model: {type(model).__name__}")
    print(f"Features: {len(features)}")
    print(f"Threshold: {threshold}")

    print("\nReading prediction data...")

    predictions = pd.read_csv(prediction_file)

    required_columns = (
        ["Source_Row", "Failure_Probability", "Predicted_Status"]
        + features
    )

    missing = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Prediction file is missing columns: {missing}"
        )

    if predictions["Source_Row"].duplicated().any():
        raise ValueError("Duplicate Source_Row values found.")

    X_raw = predictions[features].copy()

    print("\nApplying saved preprocessing pipeline...")

    transformed = preprocessor.transform(X_raw)

    if hasattr(transformed, "tocsr"):
        transformed = transformed.tocsr()

    feature_names = get_feature_names(
        preprocessor, transformed
    )

    failure_mask = (
        predictions["Predicted_Status"]
        .astype(str)
        .str.upper()
        .eq("FAILURE")
    )

    failure_indices = np.flatnonzero(failure_mask.to_numpy())

    rng = np.random.default_rng(42)

    global_indices = rng.choice(
        len(predictions),
        size=min(MAX_GLOBAL_SAMPLES, len(predictions)),
        replace=False
    )

    local_indices = failure_indices[
        np.argsort(
            predictions.iloc[failure_indices][
                "Failure_Probability"
            ].to_numpy()
        )[::-1]
    ][:MAX_LOCAL_FAILURES]

    selected_indices = np.unique(
        np.concatenate([global_indices, local_indices])
    )

    X_selected = transformed[selected_indices]

    if hasattr(X_selected, "toarray"):
        X_dense = X_selected.toarray()
    else:
        X_dense = np.asarray(X_selected)

    print(
        f"\nCalculating SHAP values for "
        f"{len(selected_indices)} selected records..."
    )

    explainer = shap.TreeExplainer(model)
    shap_output = explainer.shap_values(X_selected)
    shap_values = normalize_shap_values(shap_output)

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            "SHAP feature count does not match transformed features."
        )

    global_importance = np.mean(
        np.abs(shap_values), axis=0
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": global_importance
    }).sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    importance_df.insert(
        0, "Rank", range(1, len(importance_df) + 1)
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    global_path = (
        REPORT_DIR /
        f"{dataset}_shap_global_{timestamp}.csv"
    )

    importance_df.to_csv(global_path, index=False)

    print("\nGenerating SHAP summary plot...")

    plot_path = (
        REPORT_DIR /
        f"{dataset}_shap_summary_{timestamp}.png"
    )

    shap.summary_plot(
        shap_values,
        X_dense,
        feature_names=feature_names,
        max_display=TOP_FEATURES,
        show=False
    )

    plt.tight_layout()
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()

    print("\nGenerating individual failure explanations...")

    selected_position = {
        original_index: position
        for position, original_index in enumerate(selected_indices)
    }

    local_records = []

    for original_index in local_indices:
        position = selected_position[original_index]
        row_values = shap_values[position]

        positive_indices = np.where(row_values > 0)[0]

        if len(positive_indices) == 0:
            driver_indices = np.argsort(
                np.abs(row_values)
            )[::-1][:TOP_DRIVERS]
        else:
            driver_indices = positive_indices[
                np.argsort(row_values[positive_indices])[::-1]
            ][:TOP_DRIVERS]

        drivers = [
            f"{feature_names[i]} ({row_values[i]:.6f})"
            for i in driver_indices
        ]

        record = {
            "Source_Row": int(
                predictions.iloc[original_index]["Source_Row"]
            ),
            "Failure_Probability": float(
                predictions.iloc[original_index][
                    "Failure_Probability"
                ]
            ),
            "Predicted_Status": predictions.iloc[
                original_index
            ]["Predicted_Status"],
            "Top_Failure_Drivers": " | ".join(drivers)
        }

        local_records.append(record)

    local_df = pd.DataFrame(local_records)

    local_path = (
        REPORT_DIR /
        f"{dataset}_shap_local_{timestamp}.csv"
    )

    local_df.to_csv(local_path, index=False)

    report = {
        "dataset": dataset,
        "model": type(model).__name__,
        "threshold": threshold,
        "total_prediction_records": len(predictions),
        "shap_records_explained": len(selected_indices),
        "predicted_failure_records_explained": len(local_indices),
        "top_features": importance_df.head(TOP_FEATURES).to_dict(
            orient="records"
        ),
        "global_importance_file": str(global_path),
        "local_explanations_file": str(local_path),
        "summary_plot_file": str(plot_path)
    }

    json_path = (
        REPORT_DIR /
        f"{dataset}_shap_report_{timestamp}.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 70)
    print("SHAP EXPLAINABILITY SUMMARY")
    print("=" * 70)

    print(f"Dataset                  : {dataset}")
    print(f"Records explained        : {len(selected_indices)}")
    print(f"Failure explanations     : {len(local_indices)}")

    print("\nTOP SHAP FEATURES")
    print(
        importance_df.head(TOP_FEATURES).to_string(index=False)
    )

    print("\nREPORTS SAVED")
    print(f"Global SHAP importance : {global_path}")
    print(f"Local explanations     : {local_path}")
    print(f"SHAP summary plot      : {plot_path}")
    print(f"JSON report            : {json_path}")

    print("\nSHAP EXPLAINABILITY COMPLETED SUCCESSFULLY")


def main():
    print("=" * 70)
    print("GENERIC SHAP EXPLAINABILITY ENGINE")
    print("=" * 70)

    datasets = discover_datasets()

    if not datasets:
        raise FileNotFoundError("No configured datasets found.")

    dataset = select_dataset(datasets)
    prediction_file = select_prediction_file(dataset)

    explain_dataset(dataset, prediction_file)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nSHAP ANALYSIS FAILED")
        print(f"Error: {error}")
        raise