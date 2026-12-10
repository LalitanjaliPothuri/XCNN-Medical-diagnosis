"""
Image Preprocessing Pipeline for XCNN
Handles CLAHE, normalization, resizing, and augmentation.
"""

import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image


# ImageNet stats (DenseNet121 was pretrained on these)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
INPUT_SIZE    = 224


def apply_clahe(image_bgr: np.ndarray) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization.
    Improves visibility of subtle features in medical images.

    Args:
        image_bgr: OpenCV image in BGR format

    Returns:
        CLAHE-enhanced image in BGR format
    """
    lab   = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq    = clahe.apply(l)

    lab_eq  = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def preprocess_for_inference(image_path: str) -> tuple[torch.Tensor, np.ndarray]:
    """
    Load and preprocess a medical image for model inference.

    Steps:
        1. Read image
        2. Apply CLAHE enhancement
        3. Resize to 224x224
        4. Normalize with ImageNet stats
        5. Convert to tensor

    Args:
        image_path: path to the image file

    Returns:
        (tensor, original_rgb_array)
        tensor shape: (1, 3, 224, 224) — ready for model input
        original_rgb_array: float32 array in [0,1] for heatmap overlay
    """
    # Read image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Grayscale X-rays -> convert to 3-channel
    if len(img_bgr.shape) == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

    # CLAHE enhancement
    img_enhanced = apply_clahe(img_bgr)

    # Resize
    img_resized  = cv2.resize(img_enhanced, (INPUT_SIZE, INPUT_SIZE))

    # Keep a float RGB copy [0,1] for overlay
    img_rgb      = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_float    = img_rgb.astype(np.float32) / 255.0

    # Normalize + to tensor
    transform = transforms.Compose([
        transforms.ToTensor(),                         # (H,W,C) -> (C,H,W), /255
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tensor = transform(Image.fromarray(img_rgb)).unsqueeze(0)  # (1,3,224,224)

    return tensor, img_float


def get_training_transforms() -> transforms.Compose:
    """
    Augmentation pipeline used during training.
    Rotation, flipping, color jitter to prevent overfitting.
    """
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE + 20, INPUT_SIZE + 20)),
        transforms.RandomCrop(INPUT_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_validation_transforms() -> transforms.Compose:
    """Simple resize + normalize for validation/test sets."""
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# Compatibility aliases for older CLI scripts.
get_augmentation_transform = get_training_transforms
get_val_transform = get_validation_transforms
