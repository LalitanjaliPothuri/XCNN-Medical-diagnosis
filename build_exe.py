"""
XCNN App - EXE Packager
Builds a standalone Windows .exe that runs on any PC without Python.
Run this ONCE when your app is ready to distribute.

Requirements:
    pip install pyinstaller
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────────

APP_NAME     = "XCNN_Medical_Diagnosis"
MAIN_SCRIPT  = "app.py"
ICON_PATH    = "assets/icon.ico"          # optional - we'll create one
DIST_DIR     = "dist"
BUILD_DIR    = "build"


# ── Helpers ────────────────────────────────────────────────────────────────

def check_pyinstaller():
    """Make sure PyInstaller is installed."""
    try:
        import PyInstaller
        print(f"PyInstaller found: v{PyInstaller.__version__}")
        return True
    except ImportError:
        print("PyInstaller not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "pyinstaller"],
                       check=True)
        return True


def check_model_files():
    """Warn if model files are missing."""
    models = {
        "Chest" : "model/xcnn_chest.pth",
        "Brain" : "model/xcnn_brain.pth",
        "Skin"  : "model/xcnn_skin.pth",
    }
    print("\nModel files check:")
    all_found = True
    for name, path in models.items():
        exists = os.path.exists(path)
        status = "FOUND" if exists else "MISSING"
        print(f"  {name:10s}: {status:8s} ({path})")
        if not exists:
            all_found = False

    if not all_found:
        print("\nWARNING: Some model files are missing.")
        print("The app will still build but those models won't work.")
        print("You can copy .pth files into the dist folder manually later.\n")
    return all_found


def create_placeholder_icon():
    """Create a simple icon if none exists."""
    if os.path.exists(ICON_PATH):
        return ICON_PATH

    os.makedirs("assets", exist_ok=True)

    # Try to create icon using Pillow
    try:
        from PIL import Image, ImageDraw, ImageFont
        img  = Image.new("RGBA", (256, 256), (13, 17, 23, 255))
        draw = ImageDraw.Draw(img)

        # Draw a simple medical cross
        cx, cy = 128, 128
        draw.rectangle([cx-20, cy-70, cx+20, cy+70], fill=(88, 166, 255))
        draw.rectangle([cx-70, cy-20, cx+70, cy+20], fill=(88, 166, 255))

        icon_path = "assets/icon.ico"
        img.save(icon_path, format="ICO", sizes=[(256,256),(128,128),(64,64),(32,32)])
        print(f"Icon created: {icon_path}")
        return icon_path
    except Exception as e:
        print(f"Could not create icon ({e}), building without icon.")
        return None


def build_exe():
    """Run PyInstaller to create the .exe."""

    icon = create_placeholder_icon()

    # Collect all hidden imports PyInstaller might miss
    hidden_imports = [
        "torch",
        "torchvision",
        "torchvision.models",
        "torchvision.transforms",
        "customtkinter",
        "PIL",
        "PIL.Image",
        "PIL.ImageTk",
        "cv2",
        "numpy",
        "sklearn",
    ]

    # Data files to bundle (model weights + assets)
    data_files = [
        ("model/*.pth",  "model"),
        ("assets/*",     "assets"),
    ]

    # Build PyInstaller command
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",                          # single .exe file
        "--windowed",                         # no console window
        f"--name={APP_NAME}",
        "--clean",                            # clean build cache
        "--noconfirm",                        # overwrite without asking
    ]

    # Add icon if available
    if icon and os.path.exists(icon):
        cmd += [f"--icon={icon}"]

    # Add hidden imports
    for imp in hidden_imports:
        cmd += [f"--hidden-import={imp}"]

    # Add data files
    for src, dst in data_files:
        # Only add if source exists
        import glob
        if glob.glob(src):
            cmd += [f"--add-data={src};{dst}"]

    # Main script
    cmd.append(MAIN_SCRIPT)

    print("\nRunning PyInstaller...")
    print("This will take 3-10 minutes. Please wait...\n")
    print("Command:", " ".join(cmd[:6]), "... [truncated]")
    print()

    result = subprocess.run(cmd, capture_output=False)

    if result.returncode == 0:
        exe_path = os.path.join(DIST_DIR, f"{APP_NAME}.exe")
        if os.path.exists(exe_path):
            size_mb = os.path.getsize(exe_path) / (1024 * 1024)
            print(f"\nBUILD SUCCESSFUL!")
            print(f"EXE location : {exe_path}")
            print(f"EXE size     : {size_mb:.1f} MB")
            return exe_path
        else:
            print("\nBuild completed but .exe not found. Check dist/ folder.")
    else:
        print("\nBuild FAILED. Check error messages above.")
        return None


def create_distribution_package(exe_path: str):
    """
    Create a ready-to-share folder with:
    - The .exe file
    - Model weights
    - A simple README for end users
    """
    if not exe_path or not os.path.exists(exe_path):
        return

    pkg_dir = f"dist/{APP_NAME}_Package"
    os.makedirs(pkg_dir, exist_ok=True)
    os.makedirs(f"{pkg_dir}/model", exist_ok=True)

    # Copy exe
    shutil.copy2(exe_path, pkg_dir)

    # Copy model weights
    for pth in Path("model").glob("*.pth"):
        shutil.copy2(pth, f"{pkg_dir}/model/")
        print(f"Copied model: {pth.name}")

    # Write end-user README
    readme = f"""XCNN Medical Image Diagnosis
=============================

HOW TO USE:
1. Double-click {APP_NAME}.exe to launch
2. Select Image Type (Chest / Brain / Skin)
3. Click "Browse Model File" -> select the .pth file from the model/ folder
4. Click "Upload Medical Image" -> choose your scan
5. Click "RUN DIAGNOSIS"

MODEL FILES (in the model/ folder):
- xcnn_chest.pth  -> For chest X-rays (Normal / Pneumonia)
- xcnn_brain.pth  -> For brain MRI (Glioma / Meningioma / No Tumor / Pituitary)
- xcnn_skin.pth   -> For skin lesions (7 cancer types)

SYSTEM REQUIREMENTS:
- Windows 10 or 11 (64-bit)
- 4 GB RAM minimum
- No internet connection required
- No Python installation required

DISCLAIMER:
This tool is for educational and research purposes only.
It is not a substitute for professional medical diagnosis.
Always consult a qualified healthcare provider.
"""

    with open(f"{pkg_dir}/HOW_TO_USE.txt", "w") as f:
        f.write(readme)

    print(f"\nDistribution package ready: {pkg_dir}/")
    print(f"Contents:")
    for item in Path(pkg_dir).rglob("*"):
        if item.is_file():
            size = item.stat().st_size / (1024*1024)
            print(f"  {item.relative_to(pkg_dir)} ({size:.1f} MB)")


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  XCNN App — EXE Builder")
    print("=" * 55)

    # Step 1: Check PyInstaller
    check_pyinstaller()

    # Step 2: Check model files
    check_model_files()

    # Step 3: Build
    exe_path = build_exe()

    # Step 4: Package for distribution
    if exe_path:
        create_distribution_package(exe_path)
        print("\n" + "=" * 55)
        print("  ALL DONE!")
        print("=" * 55)
        print(f"\nShare the entire '{APP_NAME}_Package' folder")
        print("with anyone — they just double-click the .exe!")
        print("\nNo Python, no installs, no setup needed on their PC.")
