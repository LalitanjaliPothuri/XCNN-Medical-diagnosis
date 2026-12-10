"""
predict.py — Run Diagnosis on a Medical Image
==============================================
Loads your trained XCNN model and diagnoses
a single medical image, showing:
  - Predicted disease label
  - Confidence score
  - Grad-CAM heatmap overlay

How to run:
    python predict.py --image path/to/scan.jpg --model model/xcnn_trained.pth
"""

import os
import argparse
import torch
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model.xcnn_model import XCNNModel
from utils.preprocess import preprocess_for_inference
from utils.gradcam import generate_heatmap


def load_trained_model(model_path, device):
    """Load a previously trained XCNN model from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}\nTrain the model first with train.py")

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        num_classes = checkpoint["num_classes"]
        class_names = checkpoint["class_names"]
        state_dict = checkpoint["model_state"]
        val_acc = checkpoint.get("val_acc")
    else:
        state_dict = checkpoint
        num_classes = state_dict["classifier.4.weight"].shape[0]
        class_names = [str(i) for i in range(num_classes)]
        val_acc = None

    model = XCNNModel(num_classes=num_classes)
    model.register_gradcam_hooks()
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print(f"✓ Model loaded  : {model_path}")
    print(f"✓ Classes       : {class_names}")
    print(f"✓ Best Val Acc  : {val_acc if val_acc is not None else 'N/A'}")
    return model, class_names


def diagnose(image_path, model_path="model/xcnn_trained.pth",
             output_path="result.png"):
    """
    Full diagnosis pipeline for one image.

    Args:
        image_path  : path to the medical image
        model_path  : path to trained model weights
        output_path : where to save the Grad-CAM result image
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*50}")
    print(f"  XCNN Medical Diagnosis")
    print(f"{'='*50}")
    print(f"  Image  : {image_path}")
    print(f"  Device : {device}\n")

    # ── Load model ────────────────────────────
    model, class_names = load_trained_model(model_path, device)

    # ── Preprocess image ──────────────────────
    image_tensor, original_np = preprocess_for_inference(image_path)
    image_tensor = image_tensor.to(device)

    # ── Run prediction ────────────────────────
    with torch.no_grad():
        output = model(image_tensor)
        probs  = torch.softmax(output, dim=1)[0]

    predicted_idx  = probs.argmax().item()
    confidence     = probs[predicted_idx].item()
    predicted_label = class_names[predicted_idx]

    # ── Print results ─────────────────────────
    print(f"\n{'─'*40}")
    print(f"  DIAGNOSIS RESULT")
    print(f"{'─'*40}")
    print(f"  Predicted class : {predicted_label}")
    print(f"  Confidence      : {confidence * 100:.1f}%")
    print(f"\n  All class probabilities:")
    sorted_probs = sorted(enumerate(probs.tolist()), key=lambda x: x[1], reverse=True)
    for idx, prob in sorted_probs[:5]:  # Show top 5
        bar = "█" * int(prob * 30)
        print(f"    {class_names[idx]:20s} {prob*100:5.1f}% {bar}")

    # ── Generate Grad-CAM heatmap ─────────────
    print("\n  Generating Grad-CAM explanation...")

    tensor_grad = image_tensor.clone().requires_grad_(True)
    heatmap, overlay = generate_heatmap(
        model,
        tensor_grad,
        original_np,
        target_class=predicted_idx,
    )

    # ── Save result image ─────────────────────
    import cv2
    cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"\n{'='*50}")
    print(f"  Done! Open '{output_path}' to see the heatmap.")
    print(f"{'='*50}\n")

    return predicted_label, confidence, heatmap, overlay


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XCNN Medical Image Diagnosis")
    parser.add_argument("--image",  type=str, required=True,                     help="Path to medical image")
    parser.add_argument("--model",  type=str, default="model/xcnn_trained.pth",  help="Path to trained model")
    parser.add_argument("--output", type=str, default="result.png",              help="Output heatmap image path")
    args = parser.parse_args()

    diagnose(args.image, args.model, args.output)
