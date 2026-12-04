import io
import zipfile
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.io import loadmat

# -----------------------------------------
# STEP 1: Define file paths
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = ROOT / "data/raw/Supplemental_materials.zip"

MAT_FILE = (
    "Supplemental_materials/Tutorials/"
    "tutorial_4_cache.mat"
)

CACHE_METADATA = (
    ROOT / "data/processed/cached_metadata.csv"
)

OUTPUT_PATH = (
    ROOT / "data/processed/extracted_gait_features.csv"
)

# -----------------------------------------
# STEP 2: Load cached metadata
# -----------------------------------------

metadata = pd.read_csv(
    CACHE_METADATA,
    dtype={
        "sub_id": str,
        "filename": str
    }
)

print("\n===== CACHED METADATA =====")

print("Metadata shape:", metadata.shape)

print(metadata.head().to_string(index=False))

# -----------------------------------------
# STEP 3: Load running descriptive variables
# -----------------------------------------

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    data = loadmat(
        io.BytesIO(archive.read(MAT_FILE)),
        simplify_cells=True,
        variable_names=["dv_r"]
    )

dv_r = data["dv_r"]

print("\n===== RUNNING BIOMECHANICAL DATA =====")

print("Number of recordings:", len(dv_r))

# Verify recording counts and indices

assert len(metadata) == len(dv_r), (
    "Metadata and biomechanical recording "
    "counts do not match."
)

assert metadata["cache_index"].is_unique

assert np.array_equal(
    metadata["cache_index"].to_numpy(),
    np.arange(len(dv_r))
), "Cache indices are not in the expected order."

assert metadata["gaittype"].eq("run").all()

# -----------------------------------------
# STEP 4: Extract biomechanical features
# -----------------------------------------

rows = []

for index, record in enumerate(dv_r):

    row = {
        "cache_index": index
    }

    for side in ["left", "right"]:

        side_data = record[side]

        for feature, value in side_data.items():

            column_name = f"{side}_{feature}"

            arr = np.asarray(value)

            # Accept scalar numerical measurements
            if (
                arr.size == 1
                and np.issubdtype(
                    arr.dtype, np.number
                )
                and not np.iscomplexobj(arr)
            ):

                row[column_name] = float(arr.item())

            else:

                row[column_name] = np.nan

    rows.append(row)

features = pd.DataFrame(rows)

# Replace invalid infinite measurements
features = features.replace(
    [np.inf, -np.inf],
    np.nan
)

# -----------------------------------------
# STEP 5: Combine features with identifiers
# -----------------------------------------

identifiers = metadata[
    ["cache_index", "sub_id", "filename"]
].copy()

dataset = identifiers.merge(
    features,
    on="cache_index",
    how="inner",
    validate="one_to_one"
)

assert len(dataset) == len(dv_r)

# -----------------------------------------
# STEP 6: Identify feature columns
# -----------------------------------------

feature_columns = [

    col for col in dataset.columns

    if col.startswith(("left_", "right_"))

]

left_columns = [

    col for col in feature_columns

    if col.startswith("left_")

]

right_columns = [

    col for col in feature_columns

    if col.startswith("right_")

]

# -----------------------------------------
# STEP 7: Print dataset summary
# -----------------------------------------

print("\n===== EXTRACTED FEATURE DATASET =====")

print("Total recordings:", len(dataset))

print(
    "Unique participants:",
    dataset["sub_id"].nunique()
)

print("Left limb features:", len(left_columns))

print("Right limb features:", len(right_columns))

print(
    "Total biomechanical features:",
    len(feature_columns)
)

print(
    "Duplicate recording identifiers:",
    dataset.duplicated(
        subset=["sub_id", "filename"]
    ).sum()
)

print("\n===== FIRST FIVE RECORDINGS =====")

preview_columns = [

    "cache_index",
    "sub_id",
    "filename",
    "left_STRIDE_RATE",
    "right_STRIDE_RATE",
    "left_KNEE_FLEX_PEAK_ANGLE",
    "right_KNEE_FLEX_PEAK_ANGLE"

]

print(
    dataset[preview_columns]
    .head()
    .to_string(index=False)
)

# -----------------------------------------
# STEP 8: Save extracted features
# -----------------------------------------

dataset.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n===== EXTRACTION COMPLETE =====")

print("Saved dataset:", OUTPUT_PATH)

print("Dataset shape:", dataset.shape)