
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    recall_score,
    precision_score,
    f1_score
)

project_dir = Path(__file__).resolve().parent.parent

train_path = project_dir / "data" / "processed" / "train.csv"
test_path = project_dir / "data" / "processed" / "test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target = "Machine failure"

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

thresholds = train_df[features].quantile(0.95)

print("Training-derived 95th percentile thresholds:")
print(thresholds)

X_test = test_df[features]
y_test = test_df[target]

predictions = (
    (X_test > thresholds).any(axis=1)
).astype(int)

print("\nRULE-BASED BASELINE RESULTS")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("Recall:", recall_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions, zero_division=0))
print("F1 Score:", f1_score(y_test, predictions, zero_division=0))
