
import numpy as np
import pandas as pd

from pathlib import Path

# -----------------------------------------
# STEP 1: Define file paths
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data/processed/extracted_gait_features.csv"
)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

OUTPUT_PATH = (
    RESULTS / "biomechanical_feature_quality.csv"
)

# -----------------------------------------
# STEP 2: Load extracted gait features
# -----------------------------------------

df = pd.read_csv(INPUT_PATH)

print("\n===== EXTRACTED DATASET =====")

print("Dataset shape:", df.shape)
print("Total recordings:", len(df))
print("Unique participants:", df["sub_id"].nunique())

# -----------------------------------------
# STEP 3: Separate biomechanical features
# -----------------------------------------

feature_columns = [
    col for col in df.columns
    if col.startswith(("left_", "right_"))
]

features = df[feature_columns].copy()

# Replace infinite values with NaN
features = features.replace(
    [np.inf, -np.inf],
    np.nan
)

print("\n===== FEATURE DATASET =====")

print("Number of recordings:", len(features))
print("Number of features:", features.shape[1])

# -----------------------------------------
# STEP 4: Calculate feature quality statistics
# -----------------------------------------

summary = pd.DataFrame({

    "valid_count": features.notna().sum(),

    "missing_count": features.isna().sum(),

    "missing_percent":
        features.isna().mean() * 100,

    "zero_count": (features == 0).sum(),

    "zero_percent":
        (features == 0).mean() * 100,

    "unique_values": features.nunique(),

    "minimum": features.min(),

    "maximum": features.max(),

    "mean": features.mean(),

    "median": features.median(),

    "std": features.std()

})

summary.index.name = "feature"

# -----------------------------------------
# STEP 5: Identify constant features
# -----------------------------------------

constant = summary[
    summary["unique_values"] <= 1
]

print("\n===== CONSTANT OR EMPTY FEATURES =====")

print(
    constant[
        [
            "unique_values",
            "zero_percent",
            "missing_percent"
        ]
    ].to_string()
)

# -----------------------------------------
# STEP 6: Identify predominantly zero features
# -----------------------------------------

mostly_zero = summary[
    summary["zero_percent"] >= 90
]

print("\n===== FEATURES WITH 90% OR MORE ZEROS =====")

print(
    mostly_zero[
        ["zero_count", "zero_percent"]
    ].sort_values(
        "zero_percent",
        ascending=False
    ).to_string()
)

# -----------------------------------------
# STEP 7: Identify missing measurements
# -----------------------------------------

missing = summary[
    summary["missing_count"] > 0
]

print("\n===== FEATURES WITH MISSING VALUES =====")

print(
    missing[
        ["missing_count", "missing_percent"]
    ].sort_values(
        "missing_percent",
        ascending=False
    ).to_string()
)

# -----------------------------------------
# STEP 8: Identify identical bilateral features
# -----------------------------------------

identical_pairs = []

for left_col in feature_columns:

    if not left_col.startswith("left_"):
        continue

    feature_name = left_col.removeprefix("left_")

    right_col = f"right_{feature_name}"

    if right_col not in features.columns:
        continue

    left_values = features[left_col]
    right_values = features[right_col]

    # Require at least one valid measurement
    if left_values.notna().sum() == 0:
        continue

    # Compare values, including missing-value locations
    if left_values.equals(right_values):

        identical_pairs.append(feature_name)

print("\n===== IDENTICAL LEFT AND RIGHT FEATURES =====")

if identical_pairs:

    for feature in identical_pairs:
        print(feature)

else:

    print("No identical bilateral features found.")

# -----------------------------------------
# STEP 9: Save feature quality results
# -----------------------------------------

summary.to_csv(OUTPUT_PATH)

# -----------------------------------------
# STEP 10: Print final summary
# -----------------------------------------

print("\n===== FEATURE QUALITY SUMMARY =====")

print("Total recordings:", len(features))

print("Total features:", len(summary))

print("Constant or empty features:", len(constant))

print("Mostly zero features:", len(mostly_zero))

print("Features with missing values:", len(missing))

print("Identical bilateral feature pairs:",
      len(identical_pairs))

print("\nResults saved to:", OUTPUT_PATH)

print("\nFeature quality inspection complete.")
