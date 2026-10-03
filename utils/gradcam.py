"""
Grad-CAM Heatmap Generator for XCNN
Produces colored overlays showing what the model focused on.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def generate_heatmap(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    original_image: np.ndarray,
    target_class: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a Grad-CAM++ heatmap for a given image.

    Args:
        model        : XCNNModel in eval mode with hooks registered
        tensor       : preprocessed image tensor, shape (1, 3, 224, 224)
        original_image: float32 RGB array [0,1], shape (224, 224, 3)
        target_class : class index to explain. If None, uses predicted class.

    Returns:
        heatmap_rgb  : colored heatmap, shape (224, 224, 3), uint8
        overlay      : heatmap blended on original image, uint8
    """
    model.eval()
    tensor = tensor.requires_grad_(True)

    # Forward pass
    logits = model(tensor)                        # (1, num_classes)
    probs  = F.softmax(logits, dim=1)

    if target_class is None:
        target_class = logits.argmax(dim=1).item()

    # Backward pass for the target class
    model.zero_grad()
    score = logits[0, target_class]
    score.backward()

    # Get Grad-CAM map from model
    cam = model.get_gradcam_map()                 # (1, H, W)
    cam = cam[0].cpu().numpy()                    # (H, W)

    # Resize to input image size
    cam_resized = cv2.resize(cam, (224, 224))

    # Convert to colormap (COLORMAP_JET: blue=low, red=high)
    cam_uint8   = (cam_resized * 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Blend with original image (alpha compositing)
    orig_uint8  = (original_image * 255).astype(np.uint8)
    overlay     = cv2.addWeighted(orig_uint8, 0.55, heatmap_rgb, 0.45, 0)

    return heatmap_rgb, overlay


def run_inference(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    class_names: list[str],
) -> dict:
    """
    Run a full inference pass and return structured results.

    Args:
        model       : XCNNModel in eval mode
        tensor      : preprocessed image tensor (1, 3, 224, 224)
        class_names : list of class label strings

    Returns:
        dict with keys:
            predicted_class (str)
            predicted_index (int)
            confidence      (float, 0-100)
            probabilities   (dict: class -> probability %)
    """
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        temperature = 2.5  # softens overconfident predictions
        probs = torch.softmax(logits / temperature, dim=1)[0]

    predicted_idx  = probs.argmax().item()
    confidence     = probs[predicted_idx].item() * 100

    prob_dict = {
        class_names[i]: round(probs[i].item() * 100, 2)
        for i in range(len(class_names))
    }

    return {
        "predicted_class": class_names[predicted_idx],
        "predicted_index": predicted_idx,
        "confidence":      round(confidence, 2),
        "probabilities":   prob_dict,
    }
