
from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

project_dir = Path(__file__).resolve().parent.parent

data_dir = project_dir / "data" / "processed"
model_dir = project_dir / "models"

train_df = pd.read_csv(data_dir / "train.csv")

target = "Machine failure"

X_train = train_df.drop(columns=[target])
y_train = train_df[target]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

categorical_features = ["Type"]

preprocessor = ColumnTransformer([
    ("num", "passthrough", numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

parameter_grid = {
    "classifier__n_estimators": [200, 300, 500],
    "classifier__max_depth": [10, 20, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    scoring="average_precision",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True
)

print("Starting Random Forest hyperparameter tuning...")

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBEST PARAMETERS")
print(search.best_params_)

print("\nBEST CROSS-VALIDATION PR-AUC")
print(round(search.best_score_, 4))

validation_df = pd.read_csv(data_dir / "validation.csv")

X_val = validation_df.drop(columns=[target])
y_val = validation_df[target]

val_probabilities = best_model.predict_proba(X_val)[:, 1]

val_pr_auc = average_precision_score(
    y_val,
    val_probabilities
)

print("\nVALIDATION PR-AUC")
print(round(val_pr_auc, 4))

joblib.dump(
    best_model,
    model_dir / "random_forest_tuned.joblib"
)

print("\nTUNED MODEL SAVED SUCCESSFULLY!")
