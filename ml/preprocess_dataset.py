
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, save_npz

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = PROJECT_DIR / "data" / "uploads"
REPORT_DIR = PROJECT_DIR / "docs" / "dataset_reports"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
PREPROCESSOR_DIR = PROJECT_DIR / "models" / "preprocessors"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PREPROCESSOR_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if file_path.suffix.lower() == ".csv":

        if file_path.name.lower().startswith("aps_failure"):
            return pd.read_csv(
                file_path,
                skiprows=20,
                na_values=["na"]
            )

        return pd.read_csv(file_path)

    if file_path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)

    raise ValueError("Only CSV and Excel files are supported.")


def create_preprocessor(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def save_matrix(matrix, output_path):

    save_npz(
        output_path,
        csr_matrix(matrix)
    )


def preprocess_dataset(file_path):

    file_path = Path(file_path)
    dataset_name = file_path.stem

    report_path = (
        REPORT_DIR /
        f"{dataset_name}_feature_report.json"
    )

    if not report_path.exists():
        raise FileNotFoundError(
            "Feature validation report not found. "
            "Run feature_validation.py first."
        )

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    df = load_dataset(file_path)
    df.columns = df.columns.astype(str).str.strip()

    target = report["selected_target"]
    features = report["selected_features"]
    positive_label = report["positive_failure_label"]

    if target not in df.columns:
        raise ValueError("Selected target column is missing.")

    if not features:
        raise ValueError("No selected features available.")

    missing_features = [
        column for column in features
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing feature columns: {missing_features}"
        )

    print("\n" + "=" * 65)
    print("GENERIC INDUSTRIAL DATA PREPROCESSING ENGINE")
    print("=" * 65)

    print("\nDATASET:", file_path.name)
    print("TARGET:", target)

    # Remove records without target labels.
    df = df.dropna(subset=[target]).copy()

    # Convert target into binary values.
    if positive_label is None:
        print("\nTarget values:", df[target].unique())

        positive_label = input(
            "Enter the positive failure label: "
        ).strip()

    target_as_text = df[target].astype(str).str.strip()
    positive_as_text = str(positive_label).strip()

    y = (target_as_text == positive_as_text).astype(int)

    if y.nunique() != 2:
        raise ValueError(
            "Target must contain both normal and failure classes."
        )

    X = df[features].copy()

    # Identify feature types automatically.
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = [
        column for column in X.columns
        if column not in numeric_features
    ]

    print("\nFEATURE INFORMATION")
    print("Total features:", len(features))
    print("Numerical features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))

    print("\nTARGET DISTRIBUTION")
    print("Normal records:", int((y == 0).sum()))
    print("Failure records:", int((y == 1).sum()))

    # Split: 70% training, 15% validation, 15% testing.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("\nDATA SPLIT")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Testing records:", len(X_test))

    # Fit preprocessing only on training data.
    preprocessor = create_preprocessor(
        numeric_features,
        categorical_features
    )

    X_train_processed = preprocessor.fit_transform(X_train)

    X_validation_processed = preprocessor.transform(
        X_validation
    )

    X_test_processed = preprocessor.transform(X_test)

    output_dir = PROCESSED_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    save_matrix(
        X_train_processed,
        output_dir / "X_train.npz"
    )

    save_matrix(
        X_validation_processed,
        output_dir / "X_validation.npz"
    )

    save_matrix(
        X_test_processed,
        output_dir / "X_test.npz"
    )

    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_validation.to_csv(
        output_dir / "y_validation.csv", index=False
    )
    y_test.to_csv(output_dir / "y_test.csv", index=False)

    preprocessor_path = (
        PREPROCESSOR_DIR /
        f"{dataset_name}_preprocessor.joblib"
    )

    joblib.dump(preprocessor, preprocessor_path)

    metadata = {
        "dataset_name": file_path.name,
        "target_column": target,
        "positive_failure_label": str(positive_label),
        "original_features": features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "training_records": len(X_train),
        "validation_records": len(X_validation),
        "testing_records": len(X_test),
        "processed_feature_count": int(
            X_train_processed.shape[1]
        ),
        "random_state": 42,
        "preprocessing": {
            "numeric_missing_values": "Median imputation",
            "numeric_scaling": "StandardScaler",
            "categorical_missing_values": "Most frequent imputation",
            "categorical_encoding": "OneHotEncoder"
        }
    }

    with open(
        output_dir / "preprocessing_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")

    print("Processed feature count:",
          X_train_processed.shape[1])

    print("Output directory:", output_dir)
    print("Preprocessor saved:", preprocessor_path)

    print("\nGENERATED FILES")

    for item in sorted(output_dir.iterdir()):
        print("-", item.name)

    return metadata


if __name__ == "__main__":

    if len(sys.argv) > 1:
        dataset_name = sys.argv[1]
    else:
        dataset_name = input(
            "\nEnter dataset filename from data/uploads: "
        ).strip()

    dataset_path = UPLOAD_DIR / dataset_name

    try:
        preprocess_dataset(dataset_path)

    except Exception as error:
        print("\nPREPROCESSING FAILED")
        print("Reason:", error)
