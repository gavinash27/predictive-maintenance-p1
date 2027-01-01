
import json
from pathlib import Path
from datetime import datetime

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

PREDICTION_DIR = ROOT / "data" / "inference" / "predictions"
MODEL_DIR = ROOT / "models" / "trained"
ANALYSIS_DIR = ROOT / "docs" / "analysis_reports"
OUTPUT_DIR = ROOT / "docs" / "maintenance_reports"

CRITICAL_THRESHOLD = 0.80
HIGH_THRESHOLD = 0.50


def discover_datasets():
    return sorted(
        path.name
        for path in (ROOT / "data" / "processed").iterdir()
        if path.is_dir()
        and (
            MODEL_DIR /
            f"{path.name}_threshold_metadata.json"
        ).exists()
    )


def select_dataset(datasets):
    print("\nAVAILABLE DATASETS")

    for index, dataset in enumerate(datasets, 1):
        print(f"{index}. {dataset}")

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
        PREDICTION_DIR.glob(
            f"{dataset}_predictions_*.csv"
        )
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
            choice = int(
                input("\nSelect prediction file number: ")
            )

            if 1 <= choice <= len(files):
                return files[choice - 1]

        except ValueError:
            pass

        print("Invalid selection. Try again.")


def load_threshold(dataset):
    path = (
        MODEL_DIR /
        f"{dataset}_threshold_metadata.json"
    )

    with open(path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    threshold = float(metadata["optimized_threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid optimized threshold.")

    return threshold


def assign_priority(probability, threshold):

    if probability >= CRITICAL_THRESHOLD:
        return (
            "CRITICAL",
            "PREDICTED_FAILURE",
            "Immediate inspection and maintenance assessment"
        )

    if probability >= threshold:
        if probability >= HIGH_THRESHOLD:
            return (
                "HIGH",
                "PREDICTED_FAILURE",
                "Urgent maintenance inspection and assessment"
            )

        return (
            "MEDIUM",
            "PREDICTED_FAILURE",
            "Schedule preventive maintenance"
        )

    if probability >= HIGH_THRESHOLD:
        return (
            "HIGH",
            "EARLY_WARNING",
            "Schedule inspection and monitor machine condition"
        )

    return (
        "LOW",
        "NORMAL_MONITORING",
        "Continue routine monitoring"
    )


def load_shap_explanations(dataset):

    files = sorted(
        ANALYSIS_DIR.glob(
            f"{dataset}_shap_local_*.csv"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    if not files:
        print("\nWARNING: SHAP explanation file not found.")
        return None

    print(f"\nUsing SHAP file: {files[0].name}")

    shap_df = pd.read_csv(files[0])

    required = [
        "Source_Row",
        "Top_Failure_Drivers"
    ]

    missing = [
        column
        for column in required
        if column not in shap_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing SHAP columns: {missing}"
        )

    return shap_df[required]


def generate_priority_analysis(
    dataset,
    prediction_file,
    threshold
):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    print("\nReading prediction results...")

    predictions = pd.read_csv(prediction_file)

    required_columns = [
        "Source_Row",
        "Failure_Probability",
        "Predicted_Status",
        "Maintenance_Alert"
    ]

    missing = [
        column
        for column in required_columns
        if column not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    if predictions["Source_Row"].duplicated().any():
        raise ValueError(
            "Duplicate Source_Row values found."
        )

    predictions["Failure_Probability"] = pd.to_numeric(
        predictions["Failure_Probability"],
        errors="coerce"
    )

    if predictions["Failure_Probability"].isna().any():
        raise ValueError(
            "Invalid or missing failure probabilities."
        )

    if not predictions["Failure_Probability"].between(
        0, 1
    ).all():
        raise ValueError(
            "Failure probabilities must be between 0 and 1."
        )

    print("\nAssigning maintenance priorities...")

    results = predictions[
        "Failure_Probability"
    ].apply(
        lambda probability: assign_priority(
            probability,
            threshold
        )
    )

    predictions["Maintenance_Priority"] = [
        result[0] for result in results
    ]

    predictions["Alert_Type"] = [
        result[1] for result in results
    ]

    predictions["Recommended_Action"] = [
        result[2] for result in results
    ]

    predictions["Risk_Category"] = (
        predictions["Maintenance_Priority"].map({
            "CRITICAL": "Very High Risk",
            "HIGH": "High Risk",
            "MEDIUM": "Moderate Risk",
            "LOW": "Low Risk"
        })
    )

    print("\nIntegrating SHAP explanations...")

    shap_df = load_shap_explanations(dataset)

    if shap_df is not None:

        if shap_df["Source_Row"].duplicated().any():
            raise ValueError(
                "Duplicate Source_Row values in SHAP report."
            )

        predictions = predictions.merge(
            shap_df,
            on="Source_Row",
            how="left",
            validate="one_to_one"
        )

    else:
        predictions["Top_Failure_Drivers"] = (
            "SHAP explanation unavailable"
        )

    predictions["Top_Failure_Drivers"] = (
        predictions["Top_Failure_Drivers"].fillna(
            "SHAP explanation not calculated for this record"
        )
    )

    priority_order = {
        "CRITICAL": 1,
        "HIGH": 2,
        "MEDIUM": 3,
        "LOW": 4
    }

    predictions["Priority_Rank"] = (
        predictions["Maintenance_Priority"]
        .map(priority_order)
    )

    predictions = predictions.sort_values(
        by=[
            "Priority_Rank",
            "Failure_Probability"
        ],
        ascending=[True, False]
    ).reset_index(drop=True)

    predictions.insert(
        0,
        "Maintenance_Rank",
        range(1, len(predictions) + 1)
    )

    priority_counts = (
        predictions["Maintenance_Priority"]
        .value_counts()
        .to_dict()
    )

    alert_counts = (
        predictions["Alert_Type"]
        .value_counts()
        .to_dict()
    )

    predicted_failure_count = int(
        predictions["Alert_Type"]
        .eq("PREDICTED_FAILURE")
        .sum()
    )

    early_warning_count = int(
        predictions["Alert_Type"]
        .eq("EARLY_WARNING")
        .sum()
    )

    normal_count = int(
        predictions["Alert_Type"]
        .eq("NORMAL_MONITORING")
        .sum()
    )

    summary_report = {
        "dataset": dataset,
        "prediction_file": prediction_file.name,
        "total_records": len(predictions),

        "optimized_threshold": threshold,

        "priority_thresholds": {
            "critical": CRITICAL_THRESHOLD,
            "high": HIGH_THRESHOLD,
            "optimized_prediction_threshold": threshold
        },

        "alert_distribution": {
            "predicted_failures": predicted_failure_count,
            "early_warnings": early_warning_count,
            "normal_monitoring": normal_count
        },

        "maintenance_priority_counts": {
            "critical": int(
                priority_counts.get("CRITICAL", 0)
            ),
            "high": int(
                priority_counts.get("HIGH", 0)
            ),
            "medium": int(
                priority_counts.get("MEDIUM", 0)
            ),
            "low": int(
                priority_counts.get("LOW", 0)
            )
        }
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR /
        f"{dataset}_maintenance_priority_{timestamp}.csv"
    )

    summary_path = (
        OUTPUT_DIR /
        f"{dataset}_maintenance_summary_{timestamp}.json"
    )

    predictions.to_csv(
        output_path,
        index=False
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary_report,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("GENERIC MAINTENANCE PRIORITY ANALYSIS SUMMARY")
    print("=" * 70)

    print(f"Dataset                  : {dataset}")
    print(f"Total records            : {len(predictions)}")
    print(f"Optimized threshold      : {threshold}")

    print("\nALERT CLASSIFICATION")

    print(
        f"Predicted failures       : "
        f"{predicted_failure_count}"
    )

    print(
        f"Early warnings           : "
        f"{early_warning_count}"
    )

    print(
        f"Normal monitoring        : "
        f"{normal_count}"
    )

    print("\nMAINTENANCE PRIORITY DISTRIBUTION")

    for priority in [
        "CRITICAL",
        "HIGH",
        "MEDIUM",
        "LOW"
    ]:

        count = priority_counts.get(priority, 0)

        percentage = (
            count / len(predictions) * 100
            if len(predictions) > 0
            else 0
        )

        print(
            f"{priority:<12}: {count:>7} "
            f"({percentage:.2f}%)"
        )

    print("\nTOP 10 MAINTENANCE PRIORITIES")

    display_columns = [
        "Maintenance_Rank",
        "Source_Row",
        "Failure_Probability",
        "Predicted_Status",
        "Risk_Category",
        "Maintenance_Priority",
        "Alert_Type",
        "Recommended_Action"
    ]

    print(
        predictions[display_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nREPORTS SAVED")

    print(f"Priority report : {output_path}")
    print(f"Summary report  : {summary_path}")

    print(
        "\nMAINTENANCE PRIORITY ANALYSIS "
        "COMPLETED SUCCESSFULLY"
    )


def main():

    print("=" * 70)
    print("GENERIC MAINTENANCE PRIORITY ANALYSIS ENGINE")
    print("=" * 70)

    datasets = discover_datasets()

    if not datasets:
        raise FileNotFoundError(
            "No configured datasets found."
        )

    dataset = select_dataset(datasets)

    prediction_file = select_prediction_file(
        dataset
    )

    threshold = load_threshold(dataset)

    generate_priority_analysis(
        dataset,
        prediction_file,
        threshold
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(
            "\nMAINTENANCE PRIORITY ANALYSIS FAILED"
        )

        print(f"Error: {error}")

        raise
