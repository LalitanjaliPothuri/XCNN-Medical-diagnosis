import os
from io import BytesIO
import base64

import cv2
import numpy as np
from flask import Flask, render_template, request
from PIL import Image

from model.disease_info import get_disease_info
from model.xcnn_model import build_model, load_model, DISEASE_CLASSES
from utils.gradcam import generate_heatmap, run_inference
from utils.preprocess import preprocess_for_inference


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

MODEL_PATH = os.getenv("MODEL_PATH", "")
models = {}


def get_model(image_type: str):
    if image_type not in models:
        if MODEL_PATH and os.path.exists(MODEL_PATH):
            models[image_type] = load_model(MODEL_PATH, image_type)
        else:
            models[image_type] = build_model(image_type)
            models[image_type].eval()
    return models[image_type]


def image_to_base64(image_rgb: np.ndarray) -> str:
    encoded = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))[1]
    return base64.b64encode(encoded.tobytes()).decode("ascii")


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    original_image = None
    heatmap_image = None
    image_type = request.form.get("image_type", "chest")

    if request.method == "POST":
        uploaded = request.files.get("image")
        if not uploaded or uploaded.filename == "":
            result = {"error": "Please select a medical image."}
        else:
            try:
                os.makedirs("uploads", exist_ok=True)
                image_path = os.path.join("uploads", uploaded.filename)
                uploaded.save(image_path)

                image_rgb = np.asarray(Image.open(image_path).convert("RGB"))
                tensor, original_array = preprocess_for_inference(image_path)
                model = get_model(image_type)
                classes = DISEASE_CLASSES[image_type]

                result = run_inference(model, tensor, classes)
                _, overlay = generate_heatmap(
                    model,
                    tensor.clone(),
                    original_array,
                    target_class=result["predicted_index"],
                )

                original_resized = cv2.resize(image_rgb, (224, 224))
                original_image = image_to_base64(original_resized)
                heatmap_image = image_to_base64(overlay)
                result["information"] = get_disease_info(result["predicted_class"])
                result["probability_items"] = sorted(
                    result["probabilities"].items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
                result["demo_mode"] = not (MODEL_PATH and os.path.exists(MODEL_PATH))
            except Exception as error:
                result = {"error": str(error)}

    return render_template(
        "index.html",
        result=result,
        image_type=image_type,
        disease_classes=DISEASE_CLASSES,
        original_image=original_image,
        heatmap_image=heatmap_image,
    )


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
