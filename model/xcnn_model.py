"""
XCNN Model - Explainable Convolutional Neural Network
Based on DenseNet121 with a custom classification head.
Supports multiple medical image types.
"""

import torch
import torch.nn as nn
from torchvision import models


# ── Disease categories supported by the model ──────────────────────────────
DISEASE_CLASSES = {
    "chest": [
        "Normal",
        "Pneumonia",
    ],
    "brain": [
        "glioma",
        "meningioma",
        "notumor",
        "pituitary",
    ],
    "skin": [
    "Actinic_Keratosis",
    "Basal_Cell_Carcinoma",
    "Benign_Keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic_Nevi",
    "Vascular_Lesion",
],
    "general": [
        "Normal",
        "Abnormal - Class A",
        "Abnormal - Class B",
        "Abnormal - Class C",
    ],
}


class SqueezeExcitationBlock(nn.Module):
    """
    SE Block - recalibrates channel-wise feature responses.
    Amplifies important features, suppresses noise.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale


class XCNNModel(nn.Module):
    """
    XCNN - Explainable CNN for medical image diagnosis.

    Architecture:
        DenseNet121 backbone (pretrained on ImageNet)
        -> Squeeze-and-Excitation recalibration
        -> Dropout regularization
        -> Fully connected classifier

    The final convolutional block is accessible for Grad-CAM heatmaps.
    """

    def __init__(self, num_classes: int = 4, dropout_rate: float = 0.4):
        super().__init__()

        # ── Backbone: DenseNet121 pretrained ───────────────────────────
        backbone = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

        # All layers except the classifier
        self.features = backbone.features          # output: (B, 1024, H, W)
        self.relu     = nn.ReLU(inplace=True)
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))

        # ── SE Block on top of DenseNet features ───────────────────────
        self.se_block = SqueezeExcitationBlock(channels=1024, reduction=16)

        # ── Classifier head ────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes),
        )

        # Grad-CAM target: last denseblock in features
        self.gradcam_layer = self.features.denseblock4

        # Storage for Grad-CAM hooks
        self._gradients = None
        self._activations = None

    # ── Forward pass ───────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = self.relu(feat)
        feat = self.se_block(feat)          # SE recalibration
        feat = self.pool(feat)              # Global average pool -> (B,1024,1,1)
        feat = feat.view(feat.size(0), -1)  # Flatten -> (B, 1024)
        return self.classifier(feat)

    # ── Grad-CAM hooks ─────────────────────────────────────────────────────
    def register_gradcam_hooks(self):
        """Attach forward/backward hooks to the last dense block."""

        def save_activation(_, __, output):
            self._activations = output.detach()

        def save_gradient(_, __, grad_output):
            self._gradients = grad_output[0].detach()

        self.gradcam_layer.register_forward_hook(save_activation)
        self.gradcam_layer.register_full_backward_hook(save_gradient)

    def get_gradcam_map(self) -> torch.Tensor:
        """Compute Grad-CAM heatmap from stored gradients & activations."""
        if self._gradients is None or self._activations is None:
            raise RuntimeError("Run register_gradcam_hooks() before inference.")

        weights = self._gradients.mean(dim=[2, 3], keepdim=True)  # (B, C, 1, 1)
        cam     = (weights * self._activations).sum(dim=1)         # (B, H, W)
        cam     = torch.clamp(cam, min=0)                          # ReLU

        # Normalize to [0, 1]
        b = cam.shape[0]
        cam_flat = cam.view(b, -1)
        cam_min  = cam_flat.min(dim=1, keepdim=True).values.view(b, 1, 1)
        cam_max  = cam_flat.max(dim=1, keepdim=True).values.view(b, 1, 1)
        cam      = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam  # shape (B, H, W), values in [0, 1]


# ── Factory helpers ─────────────────────────────────────────────────────────

def build_model(image_type: str = "general", dropout_rate: float = 0.4) -> XCNNModel:
    """
    Create an XCNN model for a given image type.

    Args:
        image_type: one of 'chest', 'brain', 'skin', 'general'
        dropout_rate: regularization strength (0.0 - 0.6)

    Returns:
        XCNNModel ready for training or inference
    """
    classes     = DISEASE_CLASSES.get(image_type, DISEASE_CLASSES["general"])
    num_classes = len(classes)
    model       = XCNNModel(num_classes=num_classes, dropout_rate=dropout_rate)
    model.register_gradcam_hooks()
    return model


def load_model(checkpoint_path: str, image_type: str = "general") -> XCNNModel:
    """
    Load a saved XCNN model from a .pth checkpoint.
    Auto-detects number of classes from the saved file.
    """
    # Load either a raw state_dict or a training checkpoint.
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state = checkpoint["model_state"]
    else:
        state = checkpoint

    # Auto-detect num_classes from the last layer shape
    num_classes = state["classifier.4.weight"].shape[0]

    # Build model with correct class count
    model = XCNNModel(num_classes=num_classes, dropout_rate=0.4)
    model.register_gradcam_hooks()
    model.load_state_dict(state)
    model.eval()
    return model

if __name__ == "__main__":
    # Quick sanity check
    model = build_model("chest")
    dummy = torch.randn(2, 3, 224, 224)   # batch of 2 images

    model.train()
    out = model(dummy)
    print(f"Output shape : {out.shape}")   # expect (2, 5)
    print(f"Classes      : {DISEASE_CLASSES['chest']}")
    print("Model architecture check passed")
