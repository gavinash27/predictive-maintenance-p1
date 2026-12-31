
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models" / "trained"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_validation_data(dataset_name):

    dataset_path = PROCESSED_DIR / dataset_name

    X_path = dataset_path / "X_validation.npz"
    y_path = dataset_path / "y_validation.csv"

    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Validation files not found for {dataset_name}"
        )

    X_validation = load_npz(X_path).tocsr()

    y_validation = pd.read_csv(y_path).iloc[:, 0].astype(int)

    if len(np.unique(y_validation)) < 2:
        raise ValueError(
            "Validation data must contain both normal and failure classes."
        )

    return X_validation, y_validation


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    f2 = fbeta_score(
        y_true,
        predictions,
        beta=2,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": round(float(threshold), 2),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1_Score": float(f1),
        "F2_Score": float(f2),
        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp)
    }


def optimize_threshold(dataset_name):

    print("\n" + "=" * 65)
    print("GENERIC CLASSIFICATION THRESHOLD OPTIMIZATION")
    print("=" * 65)

    print(f"\nDATASET: {dataset_name}")

    model_path = (
        MODEL_DIR /
        f"{dataset_name}_best_model.joblib"
    )

    metadata_path = (
        MODEL_DIR /
        f"{dataset_name}_training_metadata.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Best model not found: {model_path}"
        )

    model = joblib.load(model_path)

    X_validation, y_validation = load_validation_data(
        dataset_name
    )

    print("\nVALIDATION INFORMATION")
    print(f"Validation samples: {len(y_validation)}")
    print(f"Normal samples: {(y_validation == 0).sum()}")
    print(f"Failure samples: {(y_validation == 1).sum()}")

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    thresholds = np.arange(0.01, 1.00, 0.01)

    results = []

    print("\nTESTING CLASSIFICATION THRESHOLDS...")

    for threshold in thresholds:

        metrics = calculate_metrics(
            y_validation,
            probabilities,
            threshold
        )

        results.append(metrics)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by=["F2_Score", "Recall", "Precision"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    best_result = comparison.iloc[0]

    best_threshold = float(best_result["Threshold"])

    comparison_path = (
        MODEL_DIR /
        f"{dataset_name}_threshold_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    optimized_metadata = {
        "dataset": dataset_name,
        "best_model_file": model_path.name,
        "threshold_selection_metric": "F2_Score",
        "optimized_threshold": best_threshold,
        "validation_metrics": {
            "precision": float(best_result["Precision"]),
            "recall": float(best_result["Recall"]),
            "f1_score": float(best_result["F1_Score"]),
            "f2_score": float(best_result["F2_Score"]),
            "true_negatives": int(best_result["True_Negatives"]),
            "false_positives": int(best_result["False_Positives"]),
            "false_negatives": int(best_result["False_Negatives"]),
            "true_positives": int(best_result["True_Positives"])
        },
        "test_dataset_used_for_threshold_selection": False
    }

    optimized_metadata_path = (
        MODEL_DIR /
        f"{dataset_name}_threshold_metadata.json"
    )

    with open(
        optimized_metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            optimized_metadata,
            file,
            indent=4
        )

    if metadata_path.exists():

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            training_metadata = json.load(file)

        training_metadata["optimized_threshold"] = best_threshold
        training_metadata["threshold_selection_metric"] = "F2_Score"

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                training_metadata,
                file,
                indent=4
            )

    print("\nTOP 10 THRESHOLD RESULTS")

    print(
        comparison.head(10).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("OPTIMIZED THRESHOLD")
    print("=" * 65)

    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Precision: {best_result['Precision']:.4f}")
    print(f"Recall: {best_result['Recall']:.4f}")
    print(f"F1-score: {best_result['F1_Score']:.4f}")
    print(f"F2-score: {best_result['F2_Score']:.4f}")

    print("\nCONFUSION MATRIX COUNTS")

    print(f"True Negatives: {int(best_result['True_Negatives'])}")
    print(f"False Positives: {int(best_result['False_Positives'])}")
    print(f"False Negatives: {int(best_result['False_Negatives'])}")
    print(f"True Positives: {int(best_result['True_Positives'])}")

    print("\nSAVED FILES")
    print(f"Threshold comparison: {comparison_path}")
    print(f"Threshold metadata: {optimized_metadata_path}")
    print(f"Updated training metadata: {metadata_path}")

    print("\nTHRESHOLD OPTIMIZATION COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":

    available_datasets = [
        folder.name
        for folder in PROCESSED_DIR.iterdir()
        if folder.is_dir()
    ]

    print("\nAVAILABLE PROCESSED DATASETS")

    for index, dataset in enumerate(available_datasets, start=1):
        print(f"{index}. {dataset}")

    dataset_name = input(
        "\nEnter dataset folder name: "
    ).strip()

    if dataset_name not in available_datasets:
        raise ValueError("Invalid dataset folder name.")

    optimize_threshold(dataset_name)
