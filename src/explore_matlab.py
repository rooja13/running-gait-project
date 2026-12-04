import zipfile
import io
import numpy as np
import h5py

from pathlib import Path
from scipy.io import loadmat, whosmat

# -----------------------------------------
# STEP 1: Define file paths
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = ROOT / "data/raw/Supplemental_materials.zip"

MAT_FILES = [
    "Supplemental_materials/Tutorials/tutorial_2.mat",
    "Supplemental_materials/Tutorials/tutorial_4_cache.mat"
]

# -----------------------------------------
# STEP 2: Inspect MATLAB variables
# -----------------------------------------

def inspect_variable(name, value):

    print(f"\nVariable: {name}")
    print(f"  Python type: {type(value).__name__}")

    if hasattr(value, "shape"):
        print(f"  Shape: {value.shape}")

    if hasattr(value, "dtype"):
        print(f"  Data type: {value.dtype}")

    # MATLAB structure converted to dictionary
    if isinstance(value, dict):

        print("  Structure fields:")

        for key, item in value.items():

            print(
                f"    {key}: "
                f"type={type(item).__name__}, "
                f"shape={getattr(item, 'shape', 'N/A')}"
            )

    # List or array containing MATLAB structures
    elif isinstance(value, (list, np.ndarray)):

        if isinstance(value, np.ndarray):
            items = value.flatten()
        else:
            items = value

        if len(items) > 0:

            first = items[0]

            if isinstance(first, dict):

                print("  Fields in first element:")

                for key, item in first.items():

                    print(
                        f"    {key}: "
                        f"type={type(item).__name__}, "
                        f"shape={getattr(item, 'shape', 'N/A')}"
                    )

            else:
                print(f"  First element type: "
                      f"{type(first).__name__}")

        if isinstance(value, np.ndarray):

            if np.issubdtype(value.dtype, np.number):

                print("  First five values:",
                      value.flatten()[:5])


# -----------------------------------------
# STEP 3: Inspect each file
# -----------------------------------------

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    for filename in MAT_FILES:

        print("\n" + "=" * 60)
        print(filename)
        print("=" * 60)

        # Read file directly from ZIP
        file_bytes = archive.read(filename)

        print(
            "File size:",
            round(len(file_bytes) / (1024 ** 2), 2),
            "MiB"
        )

        buffer = io.BytesIO(file_bytes)

        # Check whether the file uses MATLAB v7.3 / HDF5
        is_hdf5 = (
            file_bytes.startswith(b"MATLAB 7.3 MAT-file")
            or file_bytes.startswith(b"\x89HDF\r\n\x1a\n")
            or file_bytes[512:520] == b"\x89HDF\r\n\x1a\n"
        )

        if is_hdf5:

            print("Format: MATLAB v7.3 / HDF5")

            buffer.seek(0)

            with h5py.File(buffer, "r") as mat:

                def show_hdf5(name, obj):

                    if isinstance(obj, h5py.Dataset):

                        print(
                            f"{name}: "
                            f"shape={obj.shape}, "
                            f"dtype={obj.dtype}"
                        )

                    elif isinstance(obj, h5py.Group):

                        print(f"{name}: Group")

                # Limit inspection to top-level objects
                # to avoid excessively large output
                for name, obj in mat.items():

                    show_hdf5(name, obj)

                    if isinstance(obj, h5py.Group):

                        if name != "#refs#":

                            for key, child in obj.items():

                                show_hdf5(
                                    f"{name}/{key}",
                                    child
                                )

        else:

            print("Format: Conventional MATLAB MAT-file")

            # Attempt to list MATLAB variables
            print("\n===== VARIABLE SUMMARY =====")

            try:

                buffer.seek(0)

                for name, shape, dtype in whosmat(buffer):

                    print(
                        f"{name}: "
                        f"shape={shape}, "
                        f"type={dtype}"
                    )

            except Exception as e:

                print("Could not list MATLAB variables.")
                print(f"Error: {e}")

            # Attempt to load MATLAB variables directly
            print("\n===== DETAILED VARIABLES =====")

            try:

                buffer.seek(0)

                data = loadmat(
                    buffer,
                    simplify_cells=True
                )

                for name, value in data.items():

                    if not name.startswith("__"):

                        inspect_variable(name, value)

            except Exception as e:

                print("Could not load MATLAB variables.")
                print(f"Error: {e}")

                print("This file may contain unsupported "
                      "MATLAB data structures.")

                print("Continuing to the next file...")