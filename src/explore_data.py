import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# File paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/run_data_meta.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# General dataset information
print("\n===== DATASET OVERVIEW =====")

print("Dataset dimensions:", df.shape)
print("Total recordings:", len(df))
print("Unique participants:", df["sub_id"].nunique())

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\n===== INJURY STATUS =====")

print(df["InjDefn"].value_counts(dropna=False))

print("\n===== MISSING VALUES =====")

missing = pd.DataFrame({
    "Count": df.isna().sum(),
    "Percentage": df.isna().mean() * 100
})

print(missing.sort_values(
    "Percentage",
    ascending=False
))

print("\n===== DUPLICATE RECORDS =====")

print("Exact duplicates:", df.duplicated().sum())

print("Participants with multiple sessions:",
      (df["sub_id"].value_counts() > 1).sum())

# Plot injury definition distribution
counts = df["InjDefn"].fillna("Missing").value_counts()

counts.plot(kind="barh")

plt.xlabel("Number of recordings")
plt.title("Original Injury Status Distribution")
plt.tight_layout()
plt.show()

# Plot missing data
missing["Percentage"].sort_values().plot(
    kind="barh",
    figsize=(10, 8)
)

plt.xlabel("Missing values (%)")
plt.title("Missing Metadata")
plt.tight_layout()
plt.show()