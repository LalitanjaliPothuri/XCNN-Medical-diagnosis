"""
Training Pipeline for XCNN
Handles dataset loading, training loop, and model saving.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder

from model.xcnn_model import build_model, DISEASE_CLASSES
from utils.preprocess import get_training_transforms, get_validation_transforms


def compute_class_weights(dataset: ImageFolder) -> torch.Tensor:
    """
    Compute inverse-frequency weights to handle class imbalance.
    Rare classes get higher weights so the model pays more attention to them.
    """
    counts  = torch.zeros(len(dataset.classes))
    for _, label in dataset.samples:
        counts[label] += 1

    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(dataset.classes)
    return weights


def train_model(
    data_dir: str,
    image_type: str  = "general",
    epochs: int      = 50,
    batch_size: int  = 16,
    lr: float        = 1e-4,
    val_split: float = 0.2,
    save_path: str   = "model/xcnn_weights.pth",
):
    """
    Fine-tune XCNN on a local image dataset.

    Expected folder structure:
        data_dir/
            class_name_1/
                image1.jpg
                image2.png
                ...
            class_name_2/
                ...

    Args:
        data_dir   : path to dataset root folder
        image_type : 'chest', 'brain', 'skin', or 'general'
        epochs     : maximum training epochs
        batch_size : images per batch (reduce to 8 if RAM is low)
        lr         : initial learning rate
        val_split  : fraction of data used for validation
        save_path  : where to save the best model weights
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # ── Dataset ────────────────────────────────────────────────────────────
    full_dataset = ImageFolder(data_dir, transform=get_training_transforms())
    val_size     = int(len(full_dataset) * val_split)
    train_size   = len(full_dataset) - val_size

    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    # Apply validation transforms to the val split
    val_ds.dataset = ImageFolder(data_dir, transform=get_validation_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    print(f"Train samples: {train_size} | Val samples: {val_size}")
    print(f"Classes found: {full_dataset.classes}")

    # ── Model ──────────────────────────────────────────────────────────────
    num_classes = len(full_dataset.classes)
    model       = build_model(image_type).to(device)

    # Freeze backbone, only train classifier first (faster start)
    for param in model.features.parameters():
        param.requires_grad = False
    print("Phase 1: Training classifier head only (backbone frozen)")

    # ── Loss + Optimizer ───────────────────────────────────────────────────
    class_weights = compute_class_weights(full_dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer     = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── Training Loop ──────────────────────────────────────────────────────
    best_val_acc  = 0.0
    patience      = 10
    no_improve    = 0

    for epoch in range(1, epochs + 1):

        # Unfreeze backbone at epoch 10 for full fine-tuning
        if epoch == 10:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr * 0.1,
                                          weight_decay=1e-4)
            print("\nPhase 2: Full model fine-tuning (backbone unfrozen)")

        # ── Train ──────────────────────────────────────────────────────
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss    += loss.item() * images.size(0)
            preds          = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total   += labels.size(0)

        # ── Validate ───────────────────────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs  = model(images)
                loss     = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                preds    = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total   += labels.size(0)

        train_acc = train_correct / train_total * 100
        val_acc   = val_correct   / val_total   * 100
        t_loss    = train_loss / train_total
        v_loss    = val_loss   / val_total

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"Train Loss: {t_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {v_loss:.4f} Acc: {val_acc:.1f}%")

        scheduler.step()

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  --> Best model saved (val acc: {val_acc:.1f}%)")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    train_model(
        data_dir   = "data/skin_organized/train",
        image_type = "skin",
        epochs     = 30,
        batch_size = 16,
        save_path  = "model/xcnn_skin.pth",
    )