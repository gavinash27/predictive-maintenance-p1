
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models" / "trained"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_data(dataset_name):

    dataset_path = PROCESSED_DIR / dataset_name

    required_files = [
        "X_train.npz",
        "X_validation.npz",
        "y_train.csv",
        "y_validation.csv"
    ]

    for filename in required_files:
        file_path = dataset_path / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    X_train = load_npz(dataset_path / "X_train.npz").tocsr()
    X_validation = load_npz(
        dataset_path / "X_validation.npz"
    ).tocsr()

    y_train = pd.read_csv(
        dataset_path / "y_train.csv"
    ).iloc[:, 0].astype(int)

    y_validation = pd.read_csv(
        dataset_path / "y_validation.csv"
    ).iloc[:, 0].astype(int)

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training data must contain both classes.")

    if len(np.unique(y_validation)) < 2:
        raise ValueError("Validation data must contain both classes.")

    if X_train.shape[1] != X_validation.shape[1]:
        raise ValueError("Training and validation feature counts differ.")

    return X_train, X_validation, y_train, y_validation


def build_models(y_train):

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("No positive failure samples found in training data.")

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            solver="liblinear",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negative_count / positive_count,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

    return models


def evaluate_model(model, X_validation, y_validation):

    probabilities = model.predict_proba(X_validation)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "PR_AUC": float(
            average_precision_score(y_validation, probabilities)
        ),
        "ROC_AUC": float(
            roc_auc_score(y_validation, probabilities)
        ),
        "Accuracy": float(
            accuracy_score(y_validation, predictions)
        ),
        "Precision": float(
            precision_score(
                y_validation,
                predictions,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_validation,
                predictions,
                zero_division=0
            )
        ),
        "F1_Score": float(
            f1_score(
                y_validation,
                predictions,
                zero_division=0
            )
        )
    }


def train_models(dataset_name):

    print("\n" + "=" * 65)
    print("GENERIC AUTOMATED MODEL TRAINING ENGINE")
    print("=" * 65)

    print(f"\nDATASET: {dataset_name}")

    X_train, X_validation, y_train, y_validation = (
        load_processed_data(dataset_name)
    )

    print("\nDATA INFORMATION")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_validation.shape[0]}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Normal samples: {(y_train == 0).sum()}")
    print(f"Failure samples: {(y_train == 1).sum()}")

    models = build_models(y_train)

    if not XGBOOST_AVAILABLE:
        print("\nWARNING: XGBoost is not installed.")
        print("Install it using: pip install xgboost")

    results = []
    trained_models = {}

    for model_name, model in models.items():

        print("\n" + "-" * 55)
        print(f"TRAINING: {model_name}")
        print("-" * 55)

        start_time = time.time()

        try:
            model.fit(X_train, y_train)

            training_time = time.time() - start_time

            metrics = evaluate_model(
                model,
                X_validation,
                y_validation
            )

            metrics["Model"] = model_name
            metrics["Training_Time_Seconds"] = round(
                training_time, 2
            )

            results.append(metrics)
            trained_models[model_name] = model

            safe_name = model_name.lower().replace(" ", "_")

            model_path = (
                MODEL_DIR /
                f"{dataset_name}_{safe_name}.joblib"
            )

            joblib.dump(model, model_path)

            print(f"PR-AUC: {metrics['PR_AUC']:.4f}")
            print(f"ROC-AUC: {metrics['ROC_AUC']:.4f}")
            print(f"Precision: {metrics['Precision']:.4f}")
            print(f"Recall: {metrics['Recall']:.4f}")
            print(f"F1 Score: {metrics['F1_Score']:.4f}")
            print(f"Training time: {training_time:.2f} seconds")

        except Exception as error:
            print(f"Training failed: {error}")

    if not results:
        raise RuntimeError("All model training attempts failed.")

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="PR_AUC",
        ascending=False
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "Rank",
        range(1, len(comparison) + 1)
    )

    comparison_path = (
        MODEL_DIR /
        f"{dataset_name}_model_comparison.csv"
    )

    comparison.to_csv(comparison_path, index=False)

    best_model_name = comparison.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    best_model_path = (
        MODEL_DIR /
        f"{dataset_name}_best_model.joblib"
    )

    joblib.dump(best_model, best_model_path)

    metadata = {
        "dataset": dataset_name,
        "selection_metric": "PR_AUC",
        "best_model": best_model_name,
        "best_validation_pr_auc": float(
            comparison.iloc[0]["PR_AUC"]
        ),
        "threshold_used_for_comparison": 0.5,
        "models_trained": list(trained_models.keys()),
        "test_dataset_used_for_selection": False
    }

    metadata_path = (
        MODEL_DIR /
        f"{dataset_name}_training_metadata.json"
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 65)
    print("MODEL COMPARISON RESULTS")
    print("=" * 65)

    print(
        comparison[
            [
                "Rank",
                "Model",
                "PR_AUC",
                "ROC_AUC",
                "Precision",
                "Recall",
                "F1_Score"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("BEST MODEL SELECTED")
    print("=" * 65)

    print(f"Best model: {best_model_name}")
    print(
        f"Validation PR-AUC: "
        f"{comparison.iloc[0]['PR_AUC']:.4f}"
    )

    print("\nSAVED FILES")
    print(f"Model directory: {MODEL_DIR}")
    print(f"Comparison report: {comparison_path}")
    print(f"Best model: {best_model_path}")
    print(f"Metadata: {metadata_path}")

    print("\nMODEL TRAINING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":

    available_datasets = [
        folder.name
        for folder in PROCESSED_DIR.iterdir()
        if folder.is_dir()
    ]

    if not available_datasets:
        raise FileNotFoundError(
            "No processed datasets found in data/processed."
        )

    print("\nAVAILABLE PROCESSED DATASETS")

    for index, dataset in enumerate(available_datasets, start=1):
        print(f"{index}. {dataset}")

    dataset_name = input(
        "\nEnter dataset folder name: "
    ).strip()

    if dataset_name not in available_datasets:
        raise ValueError("Invalid dataset folder name.")

    train_models(dataset_name)
