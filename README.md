# XCNN — Explainable Medical Image Diagnosis
Standalone desktop app for AI-powered medical image diagnosis with Grad-CAM explainability.

## Quick Setup (Windows)

### Step 1 — Install Python
Download Python 3.10 from https://python.org
During install, CHECK "Add Python to PATH"

### Step 2 — Install dependencies
Open Command Prompt (Win+R → type cmd → Enter):
```
cd path\to\xcnn-app
pip install -r requirements.txt
```

### Step 3 — Run the app
```
python app.py
```

---

## Training Your Own Model

### Get a dataset
Download from Kaggle (free account needed):
- Chest X-ray: https://kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- Brain MRI: https://kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- Skin lesions: https://kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

Organize your data like this:
```
data/
  my_dataset/
    Normal/
      img001.jpg
      img002.jpg
    Pneumonia/
      img100.jpg
    ...
```

### Train
Edit trainer.py bottom section with your data path, then:
```
python utils/trainer.py
```
This saves model weights to model/xcnn_weights.pth

### Use trained weights in app
Click "Browse Model File" in the app sidebar → select your .pth file

---

## Package as .exe (no Python needed on other PCs)
```
pip install pyinstaller
pyinstaller --onefile --windowed app.py
```
Find the .exe in the dist/ folder.

---

## Project Structure
```
xcnn-app/
  app.py                  Main desktop application
  requirements.txt        Python dependencies
  model/
    xcnn_model.py         XCNN model architecture (DenseNet121 + SE blocks)
  utils/
    preprocess.py         CLAHE + image normalization pipeline
    gradcam.py            Grad-CAM heatmap generation
    trainer.py            Training loop with weighted loss + early stopping
  data/                   Put your datasets here
  model/                  Saved .pth weights go here
```

---

## How It Works
1. Upload any medical image (X-ray, MRI, CT, skin photo)
2. Model runs DenseNet121 + SE blocks to classify it
3. Grad-CAM highlights which regions drove the prediction
4. You see: diagnosis label + confidence + probability bars + heatmap overlay
