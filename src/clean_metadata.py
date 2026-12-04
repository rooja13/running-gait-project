import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# File paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/raw/run_data_meta.csv"
OUTPUT_DIR = ROOT / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original metadata
df = pd.read_csv(DATA_PATH)

print("Original recordings:", len(df))
print("Original participants:", df["sub_id"].nunique())

# -----------------------------------------
# STEP 1: Remove exact duplicate rows
# -----------------------------------------

df = df.drop_duplicates().copy()

# -----------------------------------------
# STEP 2: Normalize injury-related text
# -----------------------------------------

injury_columns = [
    "InjDefn",
    "InjJoint",
    "SpecInjury"
]

for col in injury_columns:
    df[col] = (
        df[col]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

# Normalize spaces in injury joint field
joint = df["InjJoint"].str.replace(
    r"\s+", "", regex=True
)

# -----------------------------------------
# STEP 3: Identify healthy participants
# -----------------------------------------

healthy_mask = (
    (df["InjDefn"] == "no injury")
    & joint.isin([
        "",
        "noinjury",
        "noinjury,noinjury"
    ])
    & (df["SpecInjury"] == "")
)

# -----------------------------------------
# STEP 4: Identify injured participants
# -----------------------------------------

injured_mask = df["InjDefn"].isin([
    "continuing to train in pain",
    "training volume/intensity affected",
    "2 workouts missed in a row"
])

# -----------------------------------------
# STEP 5: Assign classification labels
# -----------------------------------------

df["injury_label"] = pd.Series(
    pd.NA,
    index=df.index,
    dtype="Int64"
)

df.loc[healthy_mask, "injury_label"] = 0
df.loc[injured_mask, "injury_label"] = 1

# -----------------------------------------
# STEP 6: Save ambiguous records
# -----------------------------------------

excluded = df[df["injury_label"].isna()].copy()

excluded.to_csv(
    OUTPUT_DIR / "excluded_metadata.csv",
    index=False
)

print("\nExcluded recordings:", len(excluded))

# Flag injured records without positive
# injury location or diagnosis for review
review_mask = (
    injured_mask
    & joint.isin(["", "noinjury", "noinjury,noinjury"])
    & df["SpecInjury"].isin(["", "no injury"])
)

df.loc[review_mask].to_csv(
    OUTPUT_DIR / "injury_records_for_review.csv",
    index=False
)

# Retain valid preliminary labels
df = df.dropna(subset=["injury_label"]).copy()

df["injury_label"] = df["injury_label"].astype(int)

print("\nValid recordings:", len(df))

print("\nRecording label distribution:")
print(df["injury_label"].value_counts())

# Save all eligible sessions
df.to_csv(
    OUTPUT_DIR / "cleaned_all_sessions.csv",
    index=False
)

# -----------------------------------------
# STEP 7: Convert recording dates
# -----------------------------------------

df["collection_date"] = pd.to_datetime(
    df["datestring"],
    errors="coerce"
)

if df["collection_date"].isna().any():
    raise ValueError("Invalid collection dates found")

# -----------------------------------------
# STEP 8: Select earliest eligible session
# -----------------------------------------

df = df.sort_values([
    "collection_date",
    "filename"
])

df = df.drop_duplicates(
    subset="sub_id",
    keep="first"
)

# -----------------------------------------
# STEP 9: Save preliminary clean metadata
# -----------------------------------------

df.to_csv(
    OUTPUT_DIR / "cleaned_metadata.csv",
    index=False
)

print("\n===== FINAL SUMMARY =====")

print("Total participants:", len(df))

print("Healthy participants:",
      (df["injury_label"] == 0).sum())

print("Injured participants:",
      (df["injury_label"] == 1).sum())

print("\nCleaned metadata saved successfully.")



# Count final classification labels
counts = df["injury_label"].value_counts().sort_index()

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Healthy", "Injured"],
    counts.values,
    color=["steelblue", "indianred"],
    width=0.6
)

# Add counts and percentages
for bar, count in zip(bars, counts.values):

    percentage = count / len(df) * 100

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 15,
        f"{count} ({percentage:.1f}%)",
        ha="center"
    )

plt.ylabel("Number of Participants")
plt.title("Class Distribution After Data Cleaning")
plt.ylim(0, max(counts.values) * 1.15)

plt.tight_layout()
plt.show()