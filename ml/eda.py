
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "raw"

print("Dataset folder:", data_dir)

csv_files = list(data_dir.glob("*.csv"))

if not csv_files:
    print("ERROR: No CSV file found!")
    print("Files available in raw folder:")

    if data_dir.exists():
        for file in data_dir.iterdir():
            print(file.name)
    else:
        print("The raw folder does not exist.")

    raise FileNotFoundError("Please place your dataset inside data/raw")

file_path = csv_files[0]

print("Dataset found:", file_path.name)

df = pd.read_csv(file_path)

print("\n1. Dataset Shape")
print(df.shape)

print("\n2. First Five Records")
print(df.head())

print("\n3. Dataset Information")
df.info()

print("\n4. Missing Values")
print(df.isnull().sum())

print("\n5. Duplicate Records")
print(df.duplicated().sum())

print("\n6. Statistical Summary")
print(df.describe())

print("\n7. Machine Failure Distribution")
print(df["Machine failure"].value_counts())

print("\n8. Failure Percentage")
print(df["Machine failure"].value_counts(normalize=True) * 100)

sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.show()

numeric_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

df[numeric_columns].hist(figsize=(12, 8), bins=30)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.heatmap(
    df[numeric_columns + ["Machine failure"]].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Sensor Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
