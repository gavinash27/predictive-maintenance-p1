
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

model_path = project_dir / "models" / "random_forest_tuned.joblib"
validation_path = project_dir / "data" / "processed" / "validation.csv"
model_dir = project_dir / "models"

model = joblib.load(model_path)

df = pd.read_csv(validation_path)

target = "Machine failure"

X_val = df.drop(columns=[target])
y_val = df[target]

probabilities = model.predict_proba(X_val)[:, 1]

results = []

for threshold in [i / 100 for i in range(5, 51)]:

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

best = max(results, key=lambda x: x["f2_score"])

print("TUNED MODEL VALIDATION PR-AUC:")
print(round(average_precision_score(y_val, probabilities), 4))

print("\nTOP 10 THRESHOLDS:")
print(
    results_df.sort_values(
        "f2_score", ascending=False
    ).head(10).round(4).to_string(index=False)
)

print("\nBEST THRESHOLD:", best["threshold"])
print("PRECISION:", round(best["precision"], 4))
print("RECALL:", round(best["recall"], 4))
print("F2 SCORE:", round(best["f2_score"], 4))

predictions = (
    probabilities >= best["threshold"]
).astype(int)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_val, predictions))

with open(model_dir / "best_threshold_tuned.json", "w") as file:
    json.dump({
        "model": "Tuned Random Forest",
        "threshold": best["threshold"],
        "selection_metric": "F2 Score"
    }, file, indent=4)

results_df.to_csv(
    model_dir / "tuned_threshold_comparison.csv",
    index=False
)

print("\nTUNED THRESHOLD OPTIMIZATION COMPLETED!")
