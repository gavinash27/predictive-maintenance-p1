
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    fbeta_score,
    confusion_matrix,
    average_precision_score
)

project_dir = Path(__file__).resolve().parent.parent

model_path = project_dir / "models" / "random_forest.joblib"
validation_path = project_dir / "data" / "processed" / "validation.csv"
model_dir = project_dir / "models"

model = joblib.load(model_path)

df = pd.read_csv(validation_path)

target = "Machine failure"

X_val = df.drop(columns=[target])
y_val = df[target]

probabilities = model.predict_proba(X_val)[:, 1]

print("VALIDATION PR-AUC:", round(
    average_precision_score(y_val, probabilities), 4
))

thresholds = [
    0.05, 0.10, 0.15, 0.20, 0.25,
    0.30, 0.35, 0.40, 0.45, 0.50
]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f2 = fbeta_score(
        y_val, predictions, beta=2, zero_division=0
    )

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f2_score": f2
    })

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(results_df.round(4).to_string(index=False))

best_result = max(results, key=lambda item: item["f2_score"])

best_threshold = best_result["threshold"]

final_predictions = (
    probabilities >= best_threshold
).astype(int)

print("\nBEST THRESHOLD:", best_threshold)

print("\nBEST THRESHOLD PERFORMANCE")
print("Precision:", round(best_result["precision"], 4))
print("Recall:", round(best_result["recall"], 4))
print("F2 Score:", round(best_result["f2_score"], 4))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_val, final_predictions))

with open(model_dir / "best_threshold.json", "w") as file:
    json.dump({
        "model": "Random Forest",
        "threshold": best_threshold,
        "selection_metric": "F2 Score"
    }, file, indent=4)

results_df.to_csv(
    model_dir / "threshold_comparison.csv",
    index=False
)

print("\nTHRESHOLD OPTIMIZATION COMPLETED!")
