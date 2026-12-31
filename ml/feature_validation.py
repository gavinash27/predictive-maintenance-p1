
from pathlib import Path
import json
import pandas as pd
import numpy as np

from dataset_intelligence import load_dataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = PROJECT_DIR / "data" / "uploads"
REPORT_DIR = PROJECT_DIR / "docs" / "dataset_reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_KEYWORDS = [
    "machine failure",
    "failure",
    "fail",
    "fault",
    "defect",
    "breakdown",
    "class",
    "target",
    "label",
    "outcome"
]

ID_KEYWORDS = [
    "id", "udi", "serial", "machine_number",
    "record_number", "product_id"
]

LEAKAGE_KEYWORDS = [
    "twf", "hdf", "pwf", "osf", "rnf",
    "failure_mode", "failure_type",
    "failure_reason"
]

MISSING_LIMIT = 40.0


def normalize(value):
    return str(value).strip().lower().replace("_", " ")


def is_binary(series):
    values = series.dropna().unique()
    return len(values) == 2


def detect_target(df):

    candidates = []

    for column in df.columns:

        name = normalize(column)

        keyword_match = any(
            keyword in name
            for keyword in TARGET_KEYWORDS
        )

        if keyword_match and is_binary(df[column]):
            candidates.append(column)

    return candidates


def identify_positive_label(series):

    values = series.dropna().unique()

    positive_values = [
        "1", "yes", "true", "failure",
        "failed", "pos", "positive",
        "fault", "defective", "breakdown"
    ]

    for value in values:
        if str(value).strip().lower() in positive_values:
            return value

    return None


def analyze_features(df, target):

    selected_features = []
    excluded_features = {}
    review_features = []

    for column in df.columns:

        if column == target:
            continue

        name = normalize(column)
        missing_percentage = df[column].isnull().mean() * 100
        unique_count = df[column].nunique(dropna=True)

        if unique_count <= 1:
            excluded_features[column] = "Constant or empty column"
            continue

        if any(keyword in name for keyword in LEAKAGE_KEYWORDS):
            excluded_features[column] = "Possible target leakage"
            continue

        unique_ratio = unique_count / max(len(df), 1)

        id_name_match = any(
            keyword in name for keyword in ID_KEYWORDS
        )

        if id_name_match and unique_ratio >= 0.90:
            excluded_features[column] = "Possible ID column"
            continue

        if missing_percentage > MISSING_LIMIT:
            excluded_features[column] = (
                f"High missing values: {missing_percentage:.2f}%"
            )
            continue

        selected_features.append(column)

        if missing_percentage > 0:
            review_features.append({
                "column": column,
                "missing_percentage": round(
                    missing_percentage, 2
                )
            })

    return selected_features, excluded_features, review_features


def validate_dataset(file_path):

    df = load_dataset(file_path)

    df.columns = df.columns.astype(str).str.strip()

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("\n" + "=" * 65)
    print("AUTOMATIC FEATURE IDENTIFICATION AND VALIDATION")
    print("=" * 65)

    print("\nDATASET INFORMATION")
    print("Name:", Path(file_path).name)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    target_candidates = detect_target(df)

    print("\nPOSSIBLE TARGET COLUMNS")

    for column in target_candidates:
        print("-", column)

    if not target_candidates:
        raise ValueError(
            "No suitable binary target detected. "
            "Target selection is required."
        )

    if len(target_candidates) == 1:
        target = target_candidates[0]

    else:
        print("\nMultiple possible targets detected.")

        for index, column in enumerate(target_candidates, 1):
            print(f"{index}. {column}")

        choice = int(input("Select target number: "))

        if choice < 1 or choice > len(target_candidates):
            raise ValueError("Invalid target selection.")

        target = target_candidates[choice - 1]

    print("\nSELECTED TARGET:", target)

    target_missing = int(df[target].isnull().sum())

    print("\nTARGET INFORMATION")
    print("Target data type:", df[target].dtype)
    print("Missing target values:", target_missing)

    class_distribution = (
        df[target]
        .value_counts(dropna=False)
        .to_dict()
    )

    print("\nTARGET CLASS DISTRIBUTION")

    for label, count in class_distribution.items():
        print(f"{label}: {count}")

    positive_label = identify_positive_label(df[target])

    if positive_label is not None:
        print("\nPOSSIBLE FAILURE LABEL:", positive_label)
    else:
        print(
            "\nPositive failure label could not be "
            "identified automatically."
        )

    selected, excluded, review = analyze_features(
        df, target
    )

    numeric_features = [
        column for column in selected
        if pd.api.types.is_numeric_dtype(df[column])
    ]

    categorical_features = [
        column for column in selected
        if column not in numeric_features
    ]

    print("\nSELECTED FEATURES:", len(selected))

    print("\nNUMERICAL FEATURES:", len(numeric_features))

    for column in numeric_features:
        print("-", column)

    print("\nCATEGORICAL FEATURES:", len(categorical_features))

    for column in categorical_features:
        print("-", column)

    print("\nEXCLUDED FEATURES:", len(excluded))

    for column, reason in excluded.items():
        print(f"- {column}: {reason}")

    print("\nFEATURES REQUIRING MISSING-VALUE REVIEW")

    for item in review:
        print(
            f"- {item['column']}: "
            f"{item['missing_percentage']}% missing"
        )

    target_values = df[target].dropna().unique()

    if len(target_values) != 2:
        validation_status = "Not suitable for binary classification"
    elif len(selected) == 0:
        validation_status = "No usable features identified"
    else:
        validation_status = "Potentially suitable for binary classification"

    report = {
        "dataset_name": Path(file_path).name,
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "selected_target": target,
        "positive_failure_label": (
            str(positive_label)
            if positive_label is not None else None
        ),
        "target_missing_values": target_missing,
        "class_distribution": {
            str(key): int(value)
            for key, value in class_distribution.items()
        },
        "selected_features": selected,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "excluded_features": excluded,
        "features_requiring_review": review,
        "validation_status": validation_status,
        "missing_value_limit_percentage": MISSING_LIMIT
    }

    output_file = (
        REPORT_DIR /
        f"{Path(file_path).stem}_feature_report.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)

    print("\n" + "=" * 65)
    print("DATASET VALIDATION SUMMARY")
    print("=" * 65)

    print("Selected Target:", target)
    print("Selected Features:", len(selected))
    print("Excluded Features:", len(excluded))
    print("Validation Status:", validation_status)

    print("\nREPORT SAVED SUCCESSFULLY")
    print(output_file)

    return report


if __name__ == "__main__":

    dataset_name = input(
        "\nEnter dataset filename from data/uploads: "
    ).strip()

    dataset_path = UPLOAD_DIR / dataset_name

    try:
        validate_dataset(dataset_path)

    except Exception as error:
        print("\nVALIDATION FAILED")
        print("Reason:", error)
