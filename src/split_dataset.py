
"""
Running Gait Analysis
CompE 510 - Machine Learning for Engineers

Purpose:
    Split the final cleaned running gait dataset into
    stratified training and testing datasets.

    The same split will be used for all machine learning
    algorithms to ensure a fair comparison.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# ==========================================================
# 1. FILE PATHS AND CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = PROCESSED_DIR / "final_dataset.csv"
FEATURE_PATH = PROCESSED_DIR / "feature_columns.csv"

TEST_SIZE = 0.20
RANDOM_STATE = 42

TARGET_COLUMN = "injury_label"
ID_COLUMN = "sub_id"


# ==========================================================
# 2. LOAD THE FINAL DATASET
# ==========================================================

df = pd.read_csv(DATASET_PATH)

feature_columns = pd.read_csv(
    FEATURE_PATH
)["feature"].tolist()

print("\n" + "=" * 60)
print("RUNNING GAIT DATASET SPLITTING")
print("=" * 60)

print("\nOriginal dataset shape:", df.shape)
print("Number of participants:", len(df))
print("Number of biomechanical features:", len(feature_columns))


# ==========================================================
# 3. VALIDATE THE DATASET
# ==========================================================

# Verify that each participant appears only once.
assert df[ID_COLUMN].notna().all(), \
    "Missing participant identifiers detected."

assert df[ID_COLUMN].is_unique, \
    "Duplicate participants detected."

# Verify that injury labels are binary.
assert df[TARGET_COLUMN].isin([0, 1]).all(), \
    "Invalid injury labels detected."

# Verify that all predictor columns exist.
assert all(col in df.columns for col in feature_columns), \
    "One or more feature columns are missing."

# Verify that feature names are unique.
assert len(feature_columns) == len(set(feature_columns)), \
    "Duplicate feature names detected."

# Ensure identifiers and injury labels are not predictors.
assert ID_COLUMN not in feature_columns
assert TARGET_COLUMN not in feature_columns

# Verify that predictors contain numeric data.
assert all(
    pd.api.types.is_numeric_dtype(df[col])
    for col in feature_columns
), "Nonnumeric predictor detected."

print("\nDataset validation passed.")


# ==========================================================
# 4. ORIGINAL CLASS DISTRIBUTION
# ==========================================================

def print_distribution(name, dataset):

    healthy = (dataset[TARGET_COLUMN] == 0).sum()
    injured = (dataset[TARGET_COLUMN] == 1).sum()
    total = len(dataset)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Total participants: {total}")
    print(f"Healthy: {healthy} ({healthy / total:.2%})")
    print(f"Injured: {injured} ({injured / total:.2%})")


print_distribution("FULL DATASET", df)


# ==========================================================
# 5. STRATIFIED TRAINING/TESTING SPLIT
# ==========================================================

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df[TARGET_COLUMN],
    shuffle=True
)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print_distribution("TRAINING DATASET", train_df)
print_distribution("TESTING DATASET", test_df)


# ==========================================================
# 6. VERIFY PARTICIPANT SEPARATION
# ==========================================================

train_ids = set(train_df[ID_COLUMN])
test_ids = set(test_df[ID_COLUMN])

overlapping_ids = train_ids.intersection(test_ids)

assert len(overlapping_ids) == 0, \
    "Data leakage: participants appear in both datasets."

assert len(train_df) + len(test_df) == len(df), \
    "Participants were lost during splitting."

assert train_ids.union(test_ids) == set(df[ID_COLUMN]), \
    "Participant assignments are incomplete."

print("\n" + "=" * 60)
print("SPLIT VALIDATION")
print("=" * 60)

print("Overlapping participants:", len(overlapping_ids))
print("Total participants retained:", len(train_df) + len(test_df))
print("Random seed:", RANDOM_STATE)

print("Participant separation verified.")


# ==========================================================
# 7. SEPARATE PREDICTORS AND TARGET VARIABLES
# ==========================================================

X_train = train_df[feature_columns].copy()
X_test = test_df[feature_columns].copy()

y_train = train_df[TARGET_COLUMN].copy()
y_test = test_df[TARGET_COLUMN].copy()

print("\n" + "=" * 60)
print("MACHINE LEARNING DATASET DIMENSIONS")
print("=" * 60)

print("X_train:", X_train.shape)
print("X_test: ", X_test.shape)
print("y_train:", y_train.shape)
print("y_test: ", y_test.shape)

print("\nMissing predictor values:")
print("Training:", X_train.isna().sum().sum())
print("Testing: ", X_test.isna().sum().sum())


# ==========================================================
# 8. SAVE TRAINING AND TESTING DATASETS
# ==========================================================

# Complete datasets containing metadata and features.
train_df.to_csv(
    PROCESSED_DIR / "train_dataset.csv",
    index=False
)

test_df.to_csv(
    PROCESSED_DIR / "test_dataset.csv",
    index=False
)

# Predictor matrices.
X_train.to_csv(
    PROCESSED_DIR / "X_train.csv",
    index=False
)

X_test.to_csv(
    PROCESSED_DIR / "X_test.csv",
    index=False
)

# Target vectors.
y_train.to_csv(
    PROCESSED_DIR / "y_train.csv",
    index=False,
    header=True
)

y_test.to_csv(
    PROCESSED_DIR / "y_test.csv",
    index=False,
    header=True
)


# ==========================================================
# 9. SAVE PARTICIPANT SPLIT ASSIGNMENTS
# ==========================================================

train_assignments = train_df[
    [ID_COLUMN, TARGET_COLUMN]
].copy()

train_assignments["split"] = "train"

test_assignments = test_df[
    [ID_COLUMN, TARGET_COLUMN]
].copy()

test_assignments["split"] = "test"

split_assignments = pd.concat(
    [train_assignments, test_assignments],
    ignore_index=True
)

split_assignments.to_csv(
    PROCESSED_DIR / "split_assignments.csv",
    index=False
)

print("\nSplit assignments saved successfully.")


# ==========================================================
# 10. VISUALIZE CLASS DISTRIBUTIONS
# ==========================================================

datasets = {
    "Full Dataset": df,
    "Training Set": train_df,
    "Testing Set": test_df
}

healthy_counts = [
    (dataset[TARGET_COLUMN] == 0).sum()
    for dataset in datasets.values()
]

injured_counts = [
    (dataset[TARGET_COLUMN] == 1).sum()
    for dataset in datasets.values()
]

fig, ax = plt.subplots(figsize=(9, 6))

bars_healthy = ax.bar(
    datasets.keys(),
    healthy_counts,
    label="Healthy (0)"
)

bars_injured = ax.bar(
    datasets.keys(),
    injured_counts,
    bottom=healthy_counts,
    label="Injured (1)"
)

# Display counts inside each bar segment.
for i, (healthy, injured) in enumerate(
    zip(healthy_counts, injured_counts)
):

    total = healthy + injured

    ax.text(
        i,
        healthy / 2,
        f"{healthy}\n({healthy / total:.1%})",
        ha="center",
        va="center",
        color="white",
        fontweight="bold"
    )

    ax.text(
        i,
        healthy + injured / 2,
        f"{injured}\n({injured / total:.1%})",
        ha="center",
        va="center",
        color="white",
        fontweight="bold"
    )

    ax.text(
        i,
        total + 15,
        f"n = {total}",
        ha="center"
    )

ax.set_title("Stratified Training and Testing Dataset Distribution")
ax.set_ylabel("Number of Participants")
ax.set_ylim(0, max(df.shape[0], 1) * 1.12)
ax.legend()

plt.tight_layout()

figure_path = RESULTS_DIR / "train_test_distribution.png"

plt.savefig(
    figure_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================================
# 11. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("DATASET SPLITTING COMPLETE")
print("=" * 60)

output_files = [
    "train_dataset.csv",
    "test_dataset.csv",
    "X_train.csv",
    "X_test.csv",
    "y_train.csv",
    "y_test.csv",
    "split_assignments.csv"
]

for filename in output_files:
    print("Saved:", PROCESSED_DIR / filename)

print("Saved:", figure_path)

print("\nThe training and testing datasets are ready.")
print("Use the same split for all machine learning algorithms.")
