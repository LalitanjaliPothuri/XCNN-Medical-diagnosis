import os

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from model.disease_info import get_disease_info
from model.xcnn_model import build_model, load_model, DISEASE_CLASSES
from utils.gradcam import generate_heatmap
from utils.preprocess import preprocess_for_inference


@st.cache_resource
def get_model(image_type: str, model_path: str = ""):
    configured_path = model_path or os.getenv("MODEL_PATH", "")
    if configured_path and os.path.exists(configured_path):
        return load_model(configured_path, image_type), True
    return build_model(image_type).eval(), False


def run_augmented_inference(model, tensor, class_names):
    """Average predictions across flips and small crops for more stable confidence."""
    variants = [tensor]
    variants.append(torch.flip(tensor, dims=[3]))

    flipped = torch.flip(tensor, dims=[3])
    variants.append(flipped[..., 8:-8, 8:-8])

    logits = []
    model.eval()
    with torch.no_grad():
        for variant in variants:
            if variant.shape[-2:] != (224, 224):
                variant = torch.nn.functional.interpolate(
                    variant,
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False,
                )
            logits.append(model(variant))

    averaged_logits = torch.stack(logits).mean(dim=0)
    probabilities = torch.softmax(averaged_logits / 2.5, dim=1)[0]
    predicted_index = int(probabilities.argmax().item())

    probability_map = {
        class_names[index]: round(float(probabilities[index].item() * 100), 2)
        for index in range(len(class_names))
    }
    confidence = probability_map[class_names[predicted_index]]

    return {
        "predicted_class": class_names[predicted_index],
        "predicted_index": predicted_index,
        "confidence": confidence,
        "probabilities": probability_map,
    }


def confidence_level(confidence: float):
    if confidence >= 85:
        return "High", "High confidence"
    if confidence >= 65:
        return "Moderate", "Moderate confidence"
    return "Low", "Low confidence - consider this a weak indication"


st.set_page_config(page_title="XCNN Medical Diagnosis", layout="wide")
st.title("XCNN Medical Diagnosis")
st.caption("Explainable AI for chest X-ray, brain MRI, and skin lesion diagnosis")

if "diagnosis_result" not in st.session_state:
    st.session_state.diagnosis_result = None

image_type = st.selectbox("Image type", ["chest", "brain", "skin", "general"])
model_upload = st.file_uploader(
    "Optional trained model weights (.pth)",
    type=["pth"],
)

model_path = ""
if model_upload:
    os.makedirs("model", exist_ok=True)
    model_path = os.path.join("model", model_upload.name)
    with open(model_path, "wb") as model_file:
        model_file.write(model_upload.getbuffer())
    st.success(f"Loaded weight file: {model_upload.name}")

uploaded = st.file_uploader(
    "Upload a medical image",
    type=["jpg", "jpeg", "png", "bmp", "tiff"],
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    os.makedirs("uploads", exist_ok=True)
    temp_path = os.path.join("uploads", uploaded.name)
    image.save(temp_path)

    original_column, heatmap_column = st.columns(2)
    original_column.image(image, caption="Original image", use_container_width=True)

    if st.button("Run diagnosis", type="primary"):
        try:
            with st.spinner("Running XCNN analysis and generating Grad-CAM..."):
                tensor, original_array = preprocess_for_inference(temp_path)
                model, weights_loaded = get_model(image_type, model_path)
                result = run_augmented_inference(
                    model,
                    tensor,
                    DISEASE_CLASSES[image_type],
                )
                _, overlay = generate_heatmap(
                    model,
                    tensor.clone(),
                    original_array,
                    target_class=result["predicted_index"],
                )

            st.session_state.diagnosis_result = {
                "result": result,
                "overlay": overlay,
                "weights_loaded": weights_loaded,
                "image_type": image_type,
            }
        except Exception as error:
            st.session_state.diagnosis_result = None
            st.error(f"Inference Error: {error}")

saved = st.session_state.diagnosis_result
if uploaded and saved:
    result = saved["result"]
    overlay = saved["overlay"]

    heatmap_column.image(
        overlay,
        caption="Grad-CAM heatmap",
        use_container_width=True,
    )

    if saved["weights_loaded"]:
        st.success("Trained model weights loaded")
    else:
        st.warning("Demo mode: no trained model weights configured")

    confidence = result["confidence"]
    level, level_text = confidence_level(confidence)

    metric_column, diagnosis_column = st.columns([1, 2])
    metric_column.metric("Detection confidence", f"{confidence:.2f}%")
    diagnosis_column.markdown(
        f"### Diagnosis: **{result['predicted_class']}**\n"
        f"**Confidence level:** {level_text}"
    )

    info = get_disease_info(result["predicted_class"])
    st.subheader("About this condition")
    st.write(f"**{info['summary']}**")
    st.write(info["details"])

    st.subheader("Class probabilities")
    probability_items = sorted(
        result["probabilities"].items(),
        key=lambda item: item[1],
        reverse=True,
    )
    st.bar_chart(dict(probability_items))

    st.progress(min(max(int(confidence), 0), 100), text=f"Diagnosis confidence: {confidence:.2f}%")

    if level == "Low":
        st.info("Low-confidence result. A medical specialist should verify the diagnosis.")

st.warning("Educational and research use only. Not for clinical diagnosis.")
