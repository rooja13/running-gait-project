import zipfile
import io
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

RAW_METADATA = ROOT / "data/raw/run_data_meta.csv"

CLEAN_METADATA = (
    ROOT / "data/processed/cleaned_metadata.csv"
)

# -----------------------------------------
# STEP 2: Load running descriptive variables
# -----------------------------------------

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    file_bytes = archive.read(MAT_FILE)

    data = loadmat(
        io.BytesIO(file_bytes),
        simplify_cells=True,
        variable_names=["dv_r"]
    )

dv_r = data["dv_r"]

print("\n===== RUNNING DATA OVERVIEW =====")

print("Python type:", type(dv_r).__name__)
print("Number of entries:", len(dv_r))

# -----------------------------------------
# STEP 3: Inspect first recording
# -----------------------------------------

first = dv_r[0]

print("\n===== FIRST RECORDING =====")

print("Available fields:", list(first.keys()))

# Recursively inspect nested dictionaries

def inspect_features(obj, prefix=""):

    if isinstance(obj, dict):

        for key, value in obj.items():

            new_prefix = (
                f"{prefix}.{key}" if prefix else key
            )

            inspect_features(value, new_prefix)

    else:

        arr = np.asarray(obj)

        print(
            f"{prefix}: "
            f"shape={arr.shape}, "
            f"dtype={arr.dtype}, "
            f"sample={arr.flatten()[:5]}"
        )

print("\n===== LEFT LIMB FEATURES =====")

inspect_features(first["left"], "left")

print("\n===== RIGHT LIMB FEATURES =====")

inspect_features(first["right"], "right")

# -----------------------------------------
# STEP 4: Inspect recording consistency
# -----------------------------------------

print("\n===== RECORDING CONSISTENCY =====")

valid_records = 0
invalid_records = 0

for record in dv_r:

    if (
        isinstance(record, dict)
        and "left" in record
        and "right" in record
        and isinstance(record["left"], dict)
        and isinstance(record["right"], dict)
        and len(record["left"]) > 0
        and len(record["right"]) > 0
    ):

        valid_records += 1

    else:

        invalid_records += 1

print("Entries with left and right data:",
      valid_records)

print("Incomplete entries:", invalid_records)

# -----------------------------------------
# STEP 5: Compare with metadata
# -----------------------------------------

raw_meta = pd.read_csv(RAW_METADATA)

clean_meta = pd.read_csv(CLEAN_METADATA)

print("\n===== METADATA COMPARISON =====")

print("Running feature entries:", len(dv_r))

print("Original metadata rows:", len(raw_meta))

print("Original unique participants:",
      raw_meta["sub_id"].nunique())

print("Cleaned metadata rows:", len(clean_meta))

print("Cleaned unique participants:",
      clean_meta["sub_id"].nunique())

print("\n===== FIRST FIVE METADATA RECORDS =====")

print(
    raw_meta[
        ["sub_id", "datestring", "filename"]
    ].head().to_string(index=False)
)

print("\nRunning feature inspection complete.")