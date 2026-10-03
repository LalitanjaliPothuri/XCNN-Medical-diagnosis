"""
HAM10000 Skin Dataset Organizer
Reads the metadata CSV and sorts all images into class folders
automatically. Run this ONCE before training the skin model.
"""

import os
import shutil
import pandas as pd
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────────

# Path to your data folder (where HAM10000 files are)
DATA_DIR      = "data"

# The metadata CSV file
CSV_PATH      = os.path.join(DATA_DIR, "HAM10000_metadata.csv")

# The two image folders from Kaggle
IMAGE_DIRS    = [
    os.path.join(DATA_DIR, "HAM10000_images_part_1"),
    os.path.join(DATA_DIR, "HAM10000_images_part_2"),
]

# Output folder — organized by class
OUTPUT_DIR    = os.path.join(DATA_DIR, "skin_organized", "train")

# HAM10000 class code → human readable name
CLASS_NAMES = {
    "mel"   : "Melanoma",
    "nv"    : "Melanocytic_Nevi",
    "bcc"   : "Basal_Cell_Carcinoma",
    "akiec" : "Actinic_Keratosis",
    "bkl"   : "Benign_Keratosis",
    "df"    : "Dermatofibroma",
    "vasc"  : "Vascular_Lesion",
}


# ── Main Script ────────────────────────────────────────────────────────────

def build_image_index() -> dict:
    """
    Scan both image folders and build a dict:
    image_id -> full file path
    """
    index = {}
    for folder in IMAGE_DIRS:
        if not os.path.exists(folder):
            print(f"WARNING: folder not found: {folder}")
            continue
        for fname in os.listdir(folder):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                image_id = os.path.splitext(fname)[0]  # remove extension
                index[image_id] = os.path.join(folder, fname)
    print(f"Found {len(index)} images across all folders.")
    return index


def create_class_folders():
    """Create output subfolders for each class."""
    for class_name in CLASS_NAMES.values():
        folder = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(folder, exist_ok=True)


def organize(dry_run: bool = False):
    """
    Main function — reads CSV, copies each image to its class folder.

    Args:
        dry_run: if True, only prints what would happen without copying
    """
    # Check CSV exists
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: Cannot find metadata CSV at: {CSV_PATH}")
        print("Make sure HAM10000_metadata.csv is inside your data/ folder.")
        return

    # Load metadata
    df = pd.read_csv(CSV_PATH)
    print(f"Metadata loaded: {len(df)} records")
    print(f"Columns: {list(df.columns)}")
    print(f"Class distribution:\n{df['dx'].value_counts()}\n")

    # Build image index
    image_index = build_image_index()

    # Create output folders
    if not dry_run:
        create_class_folders()
        print(f"Created class folders in: {OUTPUT_DIR}\n")

    # Copy images
    copied   = 0
    skipped  = 0
    missing  = 0

    for _, row in df.iterrows():
        image_id   = row["image_id"]
        class_code = row["dx"]

        if class_code not in CLASS_NAMES:
            skipped += 1
            continue

        class_name = CLASS_NAMES[class_code]
        src_path   = image_index.get(image_id)

        if src_path is None:
            missing += 1
            continue

        # Destination path
        ext      = os.path.splitext(src_path)[1]
        dst_path = os.path.join(OUTPUT_DIR, class_name, f"{image_id}{ext}")

        if dry_run:
            print(f"Would copy: {image_id} -> {class_name}/")
        else:
            shutil.copy2(src_path, dst_path)
            copied += 1

        # Progress update every 1000 images
        if (copied + missing) % 1000 == 0 and not dry_run:
            print(f"  Progress: {copied} copied, {missing} missing...")

    # Summary
    print(f"\n{'DRY RUN ' if dry_run else ''}Done!")
    print(f"  Copied  : {copied}")
    print(f"  Skipped : {skipped}")
    print(f"  Missing : {missing}")

    if not dry_run:
        print(f"\nOrganized dataset ready at: {OUTPUT_DIR}")
        print("\nClass folders created:")
        for class_name in CLASS_NAMES.values():
            folder   = os.path.join(OUTPUT_DIR, class_name)
            count    = len(os.listdir(folder))
            print(f"  {class_name:30s}: {count} images")

        print("\nNext step — train the skin model:")
        print('  Edit trainer.py: data_dir = "data/skin_organized/train"')
        print('                   image_type = "skin_ham"')
        print("  Run: python utils/trainer.py")


if __name__ == "__main__":
    print("=" * 55)
    print("  HAM10000 Skin Dataset Organizer")
    print("=" * 55)
    print(f"Source CSV    : {CSV_PATH}")
    print(f"Image folders : {IMAGE_DIRS}")
    print(f"Output folder : {OUTPUT_DIR}")
    print()

    organize(dry_run=False)