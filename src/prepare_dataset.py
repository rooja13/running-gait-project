
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# -----------------------------------------
# STEP 1: Define file paths
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

METADATA_PATH = (
    PROCESSED / "cleaned_all_sessions.csv"
)

FEATURES_PATH = (
    PROCESSED / "extracted_gait_features.csv"
)

CACHE_PATH = (
    PROCESSED / "cached_metadata.csv"
)

REVIEW_PATH = (
    PROCESSED / "injury_records_for_review.csv"
)

OUTPUT_PATH = (
    PROCESSED / "final_dataset.csv"
)

KEYS = ["sub_id", "filename"]

# -----------------------------------------
# STEP 2: Load datasets
# -----------------------------------------

metadata = pd.read_csv(
    METADATA_PATH,
    dtype={"sub_id": str, "filename": str}
)

features = pd.read_csv(
    FEATURES_PATH,
    dtype={"sub_id": str, "filename": str}
)

cache = pd.read_csv(
    CACHE_PATH,
    dtype={"sub_id": str, "filename": str}
)

print("\n===== INPUT DATASETS =====")

print("Cleaned metadata shape:", metadata.shape)
print("Gait feature shape:", features.shape)
print("Cached metadata shape:", cache.shape)

# Normalize recording identifiers

for df in [metadata, features, cache]:

    for col in KEYS:
        df[col] = df[col].str.strip()

    assert df[KEYS].notna().all().all(), (
        "Missing recording identifiers."
    )

    assert not df.duplicated(KEYS).any(), (
        "Duplicate recording identifiers found."
    )

# -----------------------------------------
# STEP 3: Identify injury label column
# -----------------------------------------

possible_labels = [
    "injury_label",
    "label",
    "injury_status",
    "InjuryLabel",
    "target"
]

label_column = next(
    (
        col for col in possible_labels
        if col in metadata.columns
    ),
    None
)

if label_column is None:

    raise ValueError(
        "Could not identify the injury label column. "
        f"Available columns: {metadata.columns.tolist()}"
    )

metadata = metadata.rename(
    columns={label_column: "injury_label"}
)

metadata["injury_label"] = pd.to_numeric(
    metadata["injury_label"],
    errors="raise"
)

assert metadata["injury_label"].isin([0, 1]).all()

metadata["injury_label"] = (
    metadata["injury_label"].astype(int)
)

# -----------------------------------------
# STEP 4: Exclude unresolved injury records
# -----------------------------------------

if REVIEW_PATH.exists():

    review = pd.read_csv(
        REVIEW_PATH,
        dtype={"sub_id": str, "filename": str}
    )

    for col in KEYS:
        review[col] = review[col].str.strip()

    review_keys = review[KEYS].drop_duplicates()

    before = len(metadata)

    metadata = metadata.merge(
        review_keys.assign(review_flag=True),
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    metadata = metadata[
        metadata["review_flag"].isna()
    ].drop(columns="review_flag")

    print(
        "\nUnresolved injury records excluded:",
        before - len(metadata)
    )

else:

    raise FileNotFoundError(
        "Injury review file not found. "
        "Verify flagged records before continuing."
    )

# -----------------------------------------
# STEP 5: Merge metadata and gait features
# -----------------------------------------

merged = metadata.merge(
    features,
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

print("\n===== MERGED DATASET =====")

print("Eligible metadata sessions:", len(metadata))
print("Available gait recordings:", len(features))
print("Matched recordings:", len(merged))

print(
    "Eligible sessions without gait data:",
    len(metadata) - len(merged)
)

print(
    "Gait recordings without eligible metadata:",
    len(features) - len(merged)
)

print(
    "Unique matched participants:",
    merged["sub_id"].nunique()
)

# -----------------------------------------
# STEP 6: Verify cached metadata
# -----------------------------------------

cache_check = cache[
    KEYS + ["InjDefn", "cache_index"]
].rename(
    columns={
        "InjDefn": "cached_InjDefn",
        "cache_index": "verified_cache_index"
    }
)

merged = merged.merge(
    cache_check,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

assert merged["verified_cache_index"].notna().all()

assert (
    merged["cache_index"]
    == merged["verified_cache_index"]
).all(), "Cache index mismatch detected."

# Normalize injury definitions before comparison

original_status = (
    merged["InjDefn"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
)

cached_status = (
    merged["cached_InjDefn"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.lower()
)

mismatch = original_status != cached_status

print("\n===== INJURY LABEL VERIFICATION =====")

print("Injury definition mismatches:", mismatch.sum())

if mismatch.any():

    merged.loc[mismatch].to_csv(
        RESULTS / "injury_label_mismatches.csv",
        index=False
    )

    raise ValueError(
        "Injury definitions do not match. "
        "Review injury_label_mismatches.csv."
    )

# Verify binary labels against cached injury definitions

injury_mapping = {
    "no injury": 0,
    "training volume/intensity affected": 1,
    "continuing to train in pain": 1,
    "2 workouts missed in a row": 1
}

expected_labels = cached_status.map(injury_mapping)

assert expected_labels.notna().all(), (
    "Unexpected injury definition found."
)

assert expected_labels.eq(
    merged["injury_label"]
).all(), "Binary injury label mismatch."

merged = merged.drop(
    columns=[
        "cached_InjDefn",
        "verified_cache_index"
    ]
)

# -----------------------------------------
# STEP 7: Select one recording per participant
# -----------------------------------------

# Filenames contain the original recording timestamp.
# Example: 20120717T103748.json

merged["recording_date"] = pd.to_datetime(
    merged["filename"].str.replace(
        ".json", "", regex=False
    ),
    format="%Y%m%dT%H%M%S",
    errors="coerce"
)

assert merged["recording_date"].notna().all(), (
    "Unable to parse some recording timestamps."
)

merged = merged.sort_values(
    ["sub_id", "recording_date", "filename"]
)

# Keep the earliest available eligible session

final = merged.drop_duplicates(
    subset="sub_id",
    keep="first"
).copy()

final = final.reset_index(drop=True)

print("\n===== PARTICIPANT SELECTION =====")

print("Recordings before selection:", len(merged))
print("Recordings after selection:", len(final))

print(
    "Repeated sessions removed:",
    len(merged) - len(final)
)

print(
    "Unique participants:",
    final["sub_id"].nunique()
)

assert final["sub_id"].is_unique

# -----------------------------------------
# STEP 8: Identify biomechanical features
# -----------------------------------------

feature_columns = [
    col for col in final.columns
    if col.startswith(("left_", "right_"))
]

final[feature_columns] = (
    final[feature_columns]
    .replace([np.inf, -np.inf], np.nan)
)

# Preserve original features for later preprocessing

print("\n===== FEATURE SUMMARY =====")

print("Original biomechanical features:",
      len(feature_columns))

print(
    "Total missing biomechanical values:",
    final[feature_columns].isna().sum().sum()
)

# -----------------------------------------
# STEP 9: Analyze final class distribution
# -----------------------------------------

counts = (
    final["injury_label"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

healthy = counts.loc[0]
injured = counts.loc[1]

assert healthy > 0 and injured > 0

total = len(final)

print("\n===== FINAL CLASS DISTRIBUTION =====")

print(f"Healthy: {healthy} ({healthy/total:.2%})")
print(f"Injured: {injured} ({injured/total:.2%})")

print(
    f"Majority-class baseline accuracy: "
    f"{max(healthy, injured)/total:.2%}"
)

# -----------------------------------------
# STEP 10: Plot class distribution
# -----------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    ["Healthy", "Injured"],
    [healthy, injured],
    color=["steelblue", "indianred"],
    edgecolor="black"
)

for bar, count in zip(bars, [healthy, injured]):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + total * 0.015,
        f"{count}\n({count/total:.1%})",
        ha="center",
        fontsize=11
    )

ax.set_title("Final Dataset Class Distribution")
ax.set_ylabel("Number of Participants")
ax.set_ylim(0, max(healthy, injured) * 1.2)

fig.tight_layout()

fig.savefig(
    RESULTS / "final_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# -----------------------------------------
# STEP 11: Save final dataset
# -----------------------------------------

final.to_csv(
    OUTPUT_PATH,
    index=False
)

# Save a list of biomechanical predictor columns

pd.DataFrame({
    "feature": feature_columns
}).to_csv(
    PROCESSED / "feature_columns.csv",
    index=False
)

print("\n===== DATASET PREPARATION COMPLETE =====")

print("Final dataset shape:", final.shape)

print("Total participants:", len(final))

print("Biomechanical features:", len(feature_columns))

print("Dataset saved to:", OUTPUT_PATH)

print(
    "Feature list saved to:",
    PROCESSED / "feature_columns.csv"
)

print(
    "Class distribution figure saved to:",
    RESULTS / "final_class_distribution.png"
)
