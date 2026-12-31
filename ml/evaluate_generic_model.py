
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz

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


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models" / "trained"
REPORT_DIR = BASE_DIR / "docs" / "evaluation_reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_test_data(dataset_name):

    dataset_path = PROCESSED_DIR / dataset_name

    X_path = dataset_path / "X_test.npz"
    y_path = dataset_path / "y_test.csv"

    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Test data not found for dataset: {dataset_name}"
        )

    X_test = load_npz(X_path).tocsr()

    y_test = pd.read_csv(y_path).iloc[:, 0].astype(int)

    if len(np.unique(y_test)) < 2:
        raise ValueError(
            "Test dataset must contain both normal and failure classes."
        )

    return X_test, y_test


def evaluate_model(dataset_name):

    print("\n" + "=" * 70)
    print("GENERIC FINAL MODEL EVALUATION ENGINE")
    print("=" * 70)

    print(f"\nDATASET: {dataset_name}")

    model_path = (
        MODEL_DIR /
        f"{dataset_name}_best_model.joblib"
    )

    metadata_path = (
        MODEL_DIR /
        f"{dataset_name}_threshold_metadata.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Best model not found: {model_path}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Threshold metadata not found: {metadata_path}"
        )

    model = joblib.load(model_path)

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    threshold = float(
        metadata["optimized_threshold"]
    )

    X_test, y_test = load_test_data(dataset_name)

    print("\nTEST DATA INFORMATION")
    print(f"Test samples: {len(y_test)}")
    print(f"Normal samples: {(y_test == 0).sum()}")
    print(f"Failure samples: {(y_test == 1).sum()}")
    print(f"Features: {X_test.shape[1]}")

    print(f"\nOPTIMIZED THRESHOLD: {threshold:.2f}")

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    f2 = fbeta_score(
        y_test,
        predictions,
        beta=2,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    print("\nFINAL TEST PERFORMANCE")
    print("-" * 50)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"F2 Score:  {f2:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nCONFUSION MATRIX COUNTS")
    print("-" * 50)

    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives: {tp}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 50)

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Failure"],
            zero_division=0
        )
    )

    results = {
        "dataset": dataset_name,
        "model": "XGBoost",
        "optimized_threshold": threshold,
        "test_samples": int(len(y_test)),
        "normal_samples": int((y_test == 0).sum()),
        "failure_samples": int((y_test == 1).sum()),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "f2_score": float(f2),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "evaluation_split": "test",
        "threshold_selected_using": "validation"
    }

    json_path = (
        REPORT_DIR /
        f"{dataset_name}_final_evaluation.json"
    )

    csv_path = (
        REPORT_DIR /
        f"{dataset_name}_final_evaluation.csv"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    pd.DataFrame([results]).to_csv(
        csv_path,
        index=False
    )

    print("\nSAVED REPORTS")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")

    print("\nFINAL MODEL EVALUATION COMPLETED.")


if __name__ == "__main__":

    available_datasets = [
        folder.name
        for folder in PROCESSED_DIR.iterdir()
        if folder.is_dir()
    ]

    print("\nAVAILABLE PROCESSED DATASETS")

    for index, dataset in enumerate(
        available_datasets,
        start=1
    ):
        print(f"{index}. {dataset}")

    dataset_name = input(
        "\nEnter dataset folder name: "
    ).strip()

    if dataset_name not in available_datasets:
        raise ValueError("Invalid dataset folder name.")

    evaluate_model(dataset_name)
