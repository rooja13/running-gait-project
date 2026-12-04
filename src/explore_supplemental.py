import zipfile
from pathlib import Path

# Define file paths
ROOT = Path(__file__).resolve().parents[1]

ZIP_PATH = ROOT / "data/raw/Supplemental_materials.zip"

# Open the archive without extracting it
with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    print("\n===== SUPPLEMENTAL MATERIALS =====\n")

    total_size = 0

    for file in archive.infolist():

        if file.is_dir():
            continue

        size_mb = file.file_size / (1024 ** 2)

        total_size += file.file_size

        print(f"{size_mb:10.2f} MB | {file.filename}")

    print("\n===== MATLAB DATA FILES =====\n")

    for file in archive.infolist():

        if file.filename.lower().endswith(".mat"):

            size_mb = file.file_size / (1024 ** 2)

            print(f"{size_mb:10.2f} MB | {file.filename}")

    print("\n===== STORAGE SUMMARY =====")

    print(
        "Compressed archive size:",
        round(ZIP_PATH.stat().st_size / (1024 ** 3), 2),
        "GiB"
    )

    print(
        "Total uncompressed size:",
        round(total_size / (1024 ** 3), 2),
        "GiB"
    )