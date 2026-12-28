
from pathlib import Path
import json
import joblib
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

project_dir = Path(__file__).resolve().parent.parent

data_dir = project_dir / "data" / "processed"
model_dir = project_dir / "models"

model_path = model_dir / "random_forest_tuned.joblib"
threshold_path = model_dir / "best_threshold_tuned.json"
test_path = data_dir / "test.csv"

model = joblib.load(model_path)

with open(threshold_path, "r") as file:
    threshold_config = json.load(file)

threshold = threshold_config["threshold"]

test_df = pd.read_csv(test_path)

target = "Machine failure"

X_test = test_df.drop(columns=[target])
y_test = test_df[target]

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= threshold).astype(int)

print("=" * 55)
print("FINAL PREDICTIVE MAINTENANCE MODEL EVALUATION")
print("=" * 55)

print("\nModel: Tuned Random Forest")
print("Classification Threshold:", threshold)
print("Test Records:", len(test_df))

print("\nPERFORMANCE METRICS")

metrics = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, zero_division=0),
    "Recall": recall_score(y_test, predictions, zero_division=0),
    "F1 Score": f1_score(y_test, predictions, zero_division=0),
    "F2 Score": fbeta_score(y_test, predictions, beta=2, zero_division=0),
    "PR-AUC": average_precision_score(y_test, probabilities),
    "ROC-AUC": roc_auc_score(y_test, probabilities)
}

for name, value in metrics.items():
    print(f"{name}: {value:.4f} ({value * 100:.2f}%)")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

results_df = pd.DataFrame([
    {
        "Model": "Tuned Random Forest",
        "Threshold": threshold,
        **metrics
    }
])

results_df.to_csv(
    model_dir / "final_test_results.csv",
    index=False
)

print("\nFINAL RESULTS SAVED SUCCESSFULLY!")
print("File:", model_dir / "final_test_results.csv")
