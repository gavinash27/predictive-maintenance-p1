
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

project_dir = Path(__file__).resolve().parent.parent

data_path = project_dir / "data" / "raw"
output_path = project_dir / "data" / "processed"

output_path.mkdir(parents=True, exist_ok=True)

csv_files = list(data_path.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("Dataset not found in data/raw")

df = pd.read_csv(csv_files[0])

print("Original Dataset Shape:", df.shape)

target = "Machine failure"

drop_columns = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

X = df.drop(columns=drop_columns + [target])
y = df[target]

train_df, temp_df = train_test_split(
    df.drop(columns=drop_columns),
    test_size=0.30,
    random_state=42,
    stratify=y
)

validation_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df[target]
)

train_df.to_csv(output_path / "train.csv", index=False)
validation_df.to_csv(output_path / "validation.csv", index=False)
test_df.to_csv(output_path / "test.csv", index=False)

print("\nFEATURES SELECTED:")
print(X.columns.tolist())

print("\nTRAINING DATA:", train_df.shape)
print("VALIDATION DATA:", validation_df.shape)
print("TEST DATA:", test_df.shape)

print("\nTRAINING FAILURE DISTRIBUTION:")
print(train_df[target].value_counts())

print("\nVALIDATION FAILURE DISTRIBUTION:")
print(validation_df[target].value_counts())

print("\nTEST FAILURE DISTRIBUTION:")
print(test_df[target].value_counts())

print("\nDATA PREPARATION COMPLETED!")
