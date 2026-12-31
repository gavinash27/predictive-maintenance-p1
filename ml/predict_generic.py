
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
UPLOAD_DIR = PROJECT_ROOT / "data" / "inference" / "uploads"
PREDICTION_DIR = PROJECT_ROOT / "data" / "inference" / "predictions"

MODEL_DIR = PROJECT_ROOT / "models" / "trained"
PREPROCESSOR_DIR = PROJECT_ROOT / "models" / "preprocessors"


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

        preprocessor_file = (
            PREPROCESSOR_DIR /
            f"{dataset_dir.name}_preprocessor.joblib"
        )

        if (
            metadata_file.exists()
            and threshold_file.exists()
            and preprocessor_file.exists()
        ):
            datasets.append(dataset_dir.name)

    return sorted(datasets)


def load_configuration(dataset_name):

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
        preprocessing_metadata = json.load(file)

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

    if not model_file.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_file}"
        )

    if not preprocessor_file.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {preprocessor_file}"
        )

    model = joblib.load(model_file)

    preprocessor = joblib.load(preprocessor_file)

    threshold = float(
        threshold_metadata["optimized_threshold"]
    )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Optimized threshold must be between 0 and 1."
        )

    return (
        preprocessing_metadata,
        model,
        preprocessor,
        threshold
    )


def resolve_input_file(filename):

    input_path = Path(filename)

    if input_path.is_absolute() and input_path.exists():
        return input_path

    if input_path.exists():
        return input_path.resolve()

    upload_path = UPLOAD_DIR / filename

    if upload_path.exists():
        return upload_path

    raise FileNotFoundError(
        f"Input CSV not found. Checked:\n"
        f"{input_path}\n{upload_path}"
    )


def read_input_dataset(input_file, dataset_name):

    if dataset_name.lower().startswith("aps_failure"):

        print(
            "APS dataset format detected. "
            "Skipping 20 introductory lines..."
        )

        input_df = pd.read_csv(
            input_file,
            skiprows=20,
            na_values=["na", "NA", "NaN"],
            low_memory=False
        )

    else:

        input_df = pd.read_csv(
            input_file,
            low_memory=False
        )

    if input_df.empty:
        raise ValueError(
            "The input CSV contains no records."
        )

    input_df.columns = input_df.columns.astype(str).str.strip()

    return input_df


def prepare_input_data(input_df, metadata):

    required_features = metadata["original_features"]

    numeric_features = metadata["numeric_features"]

    missing_features = [
        feature
        for feature in required_features
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            "The input dataset is missing required features:\n"
            + "\n".join(missing_features)
        )

    feature_df = input_df[required_features].copy()

    for column in numeric_features:

        feature_df[column] = pd.to_numeric(
            feature_df[column],
            errors="coerce"
        )

    if feature_df.empty:
        raise ValueError(
            "No valid input records available."
        )

    return feature_df


def get_failure_probability(
    model,
    transformed_data,
    positive_label
):

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The selected model does not support predict_proba()."
        )

    probabilities = model.predict_proba(
        transformed_data
    )

    classes = list(model.classes_)

    positive_index = None

    for index, class_value in enumerate(classes):

        if str(class_value) == str(positive_label):

            positive_index = index
            break

    if positive_index is None:

        for index, class_value in enumerate(classes):

            if str(class_value) == "1":

                positive_index = index
                break

    if positive_index is None:

        raise ValueError(
            "Could not identify the positive failure class. "
            f"Model classes: {classes}"
        )

    return probabilities[:, positive_index]


def generate_predictions(
    feature_df,
    model,
    preprocessor,
    threshold,
    positive_label
):

    transformed_data = preprocessor.transform(
        feature_df
    )

    failure_probabilities = get_failure_probability(
        model,
        transformed_data,
        positive_label
    )

    predicted_failure = (
        failure_probabilities >= threshold
    )

    results = feature_df.copy()

    results.insert(
        0,
        "Source_Row",
        range(1, len(results) + 1)
    )

    results["Failure_Probability"] = (
        failure_probabilities
    )

    results["Predicted_Status"] = [
        "FAILURE" if prediction else "NORMAL"
        for prediction in predicted_failure
    ]

    results["Maintenance_Alert"] = [
        "URGENT MAINTENANCE REQUIRED"
        if prediction
        else "NORMAL - CONTINUE MONITORING"
        for prediction in predicted_failure
    ]

    results["Applied_Threshold"] = threshold

    return results


def save_predictions(
    results,
    dataset_name,
    input_file
):

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_file = (
        PREDICTION_DIR /
        f"{dataset_name}_predictions_{timestamp}.csv"
    )

    results.to_csv(
        output_file,
        index=False
    )

    return output_file


def main():

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)

    print(
        "GENERIC INDUSTRIAL PREDICTIVE INFERENCE ENGINE"
    )

    print("=" * 65)

    available_datasets = discover_datasets()

    if not available_datasets:

        raise RuntimeError(
            "No trained datasets were found. "
            "Complete preprocessing and model training first."
        )

    print("\nAVAILABLE TRAINED DATASETS")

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

        raise ValueError(
            "Invalid dataset selection."
        )

    dataset_name = available_datasets[
        selection - 1
    ]

    filename = input(
        "\nEnter input CSV filename "
        "(place it inside data/inference/uploads): "
    ).strip().strip('"')

    if not filename:

        raise ValueError(
            "Input filename cannot be empty."
        )

    input_file = resolve_input_file(filename)

    if input_file.suffix.lower() != ".csv":

        raise ValueError(
            "Only CSV input files are supported."
        )

    print("\nLoading trained model and preprocessor...")

    (
        metadata,
        model,
        preprocessor,
        threshold
    ) = load_configuration(dataset_name)

    print(f"Dataset: {dataset_name}")
    print(f"Model: {model.__class__.__name__}")
    print(f"Optimized threshold: {threshold}")

    print("\nReading input dataset...")

    input_df = read_input_dataset(
        input_file,
        dataset_name
    )

    feature_df = prepare_input_data(
        input_df,
        metadata
    )

    print(f"Input records: {len(feature_df)}")

    print(
        f"Required features: "
        f"{len(metadata['original_features'])}"
    )

    print("\nGenerating predictions...")

    results = generate_predictions(
        feature_df,
        model,
        preprocessor,
        threshold,
        metadata["positive_failure_label"]
    )

    output_file = save_predictions(
        results,
        dataset_name,
        input_file
    )

    normal_count = int(
        (
            results["Predicted_Status"] == "NORMAL"
        ).sum()
    )

    failure_count = int(
        (
            results["Predicted_Status"] == "FAILURE"
        ).sum()
    )

    total_records = len(results)

    failure_percentage = (
        failure_count / total_records
    ) * 100

    print("\n" + "=" * 65)

    print("PREDICTION SUMMARY")

    print("=" * 65)

    print(f"Dataset              : {dataset_name}")
    print(f"Input file           : {input_file.name}")
    print(f"Total records        : {total_records}")
    print(f"Normal predictions   : {normal_count}")
    print(f"Failure predictions  : {failure_count}")

    print(
        f"Failure percentage  : "
        f"{failure_percentage:.2f}%"
    )

    print(f"Applied threshold    : {threshold}")

    print("\nPrediction output saved:")

    print(output_file)

    print("\n" + "=" * 65)

    print("INFERENCE COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nINFERENCE FAILED")

        print(f"Reason: {error}")
