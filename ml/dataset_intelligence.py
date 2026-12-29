
from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = PROJECT_DIR / "data" / "uploads"
REPORT_DIR = PROJECT_DIR / "docs" / "dataset_reports"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FAILURE_KEYWORDS = [
    "failure", "fail", "fault", "defect",
    "breakdown", "target", "status", "condition",
    "class", "label", "outcome"
]

RUL_KEYWORDS = [
    "rul", "remaining_useful_life",
    "remaining_life", "life_remaining"
]

ID_KEYWORDS = [
    "id", "udi", "serial", "machine_number",
    "record_number"
]

TIME_KEYWORDS = [
    "date", "time", "timestamp"
]



def load_dataset(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension == ".csv":

        if file_path.name.lower().startswith("aps_failure"):
            return pd.read_csv(
                file_path,
                skiprows=20,
                na_values=["na"]
            )

        return pd.read_csv(file_path)

    if extension in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)

    raise ValueError(
        "Unsupported format. Upload CSV or Excel files."
    )



def find_candidates(columns, keywords):
    return [
        column for column in columns
        if any(word in str(column).lower() for word in keywords)
    ]


def analyze_dataset(file_path):
    df = load_dataset(file_path)

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if len(df.columns) < 2:
        raise ValueError(
            "Dataset must contain at least two columns."
        )

    df.columns = df.columns.astype(str).str.strip()

    rows, columns = df.shape

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    datetime_candidates = find_candidates(
        df.columns, TIME_KEYWORDS
    )

    failure_candidates = find_candidates(
        df.columns, FAILURE_KEYWORDS
    )

    rul_candidates = find_candidates(
        df.columns, RUL_KEYWORDS
    )

    id_candidates = find_candidates(
        df.columns, ID_KEYWORDS
    )

    binary_columns = []

    for column in df.columns:
        unique_values = df[column].dropna().unique()

        if len(unique_values) == 2:
            binary_columns.append(column)

    missing_values = df.isnull().sum()

    duplicate_count = int(df.duplicated().sum())

    report = {
        "dataset_name": Path(file_path).name,
        "rows": int(rows),
        "columns": int(columns),
        "missing_values_total": int(missing_values.sum()),
        "duplicate_rows": duplicate_count,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "binary_columns": binary_columns,
        "possible_failure_targets": failure_candidates,
        "possible_rul_targets": rul_candidates,
        "possible_id_columns": id_candidates,
        "possible_time_columns": datetime_candidates,
        "column_details": {}
    }

    for column in df.columns:
        report["column_details"][column] = {
            "data_type": str(df[column].dtype),
            "unique_values": int(df[column].nunique()),
            "missing_values": int(df[column].isnull().sum()),
            "missing_percentage": round(
                df[column].isnull().mean() * 100, 2
            )
        }

    print("\n" + "=" * 65)
    print("GENERIC INDUSTRIAL DATASET INTELLIGENCE REPORT")
    print("=" * 65)

    print("\nDATASET INFORMATION")
    print("Dataset:", report["dataset_name"])
    print("Rows:", rows)
    print("Columns:", columns)

    print("\nDATA QUALITY")
    print("Missing Values:", report["missing_values_total"])
    print("Duplicate Rows:", duplicate_count)

    print("\nNUMERICAL FEATURES")
    for column in numeric_columns:
        print("-", column)

    print("\nCATEGORICAL FEATURES")
    for column in categorical_columns:
        print("-", column)

    print("\nBINARY COLUMNS")
    for column in binary_columns:
        print("-", column)

    print("\nPOSSIBLE FAILURE TARGET COLUMNS")
    for column in failure_candidates:
        print("-", column)

    print("\nPOSSIBLE RUL TARGET COLUMNS")
    for column in rul_candidates:
        print("-", column)

    print("\nPOSSIBLE ID COLUMNS")
    for column in id_candidates:
        print("-", column)

    print("\nPOSSIBLE TIME COLUMNS")
    for column in datetime_candidates:
        print("-", column)

    print("\nCOLUMN DETAILS")

    for column, details in report["column_details"].items():
        print(
            f"{column}: "
            f"Type={details['data_type']}, "
            f"Unique={details['unique_values']}, "
            f"Missing={details['missing_values']}"
        )

    print("\nPREDICTION MODE SUGGESTIONS")

    if failure_candidates or binary_columns:
        print(
            "Supervised failure prediction: "
            "Possible - verify the target column."
        )
    else:
        print(
            "Supervised failure prediction: "
            "No obvious binary target identified."
        )

    if numeric_columns:
        print(
            "Anomaly detection: "
            "Potentially suitable - numerical features found."
        )
    else:
        print(
            "Anomaly detection: "
            "Needs suitable numerical sensor features."
        )

    if rul_candidates:
        print(
            "Remaining Useful Life prediction: "
            "Possible - verify the RUL target."
        )
    else:
        print(
            "Remaining Useful Life prediction: "
            "No obvious RUL target identified."
        )

    output_file = (
        REPORT_DIR /
        f"{Path(file_path).stem}_report.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)

    print("\nREPORT SAVED SUCCESSFULLY")
    print(output_file)

    return report


if __name__ == "__main__":

    if len(sys.argv) > 1:
        dataset_path = Path(sys.argv[1])
    else:
        dataset_name = input(
            "\nEnter dataset filename from data/uploads: "
        ).strip()

        dataset_path = UPLOAD_DIR / dataset_name

    try:
        analyze_dataset(dataset_path)

    except Exception as error:
        print("\nDATASET ANALYSIS FAILED")
        print("Reason:", error)
