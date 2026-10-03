"""
train.py — XCNN Model Training Script
======================================
Trains the hybrid DenseNet + EfficientNet model
on your medical image dataset.

How to run:
    python train.py --data_dir path/to/dataset --num_classes 10 --epochs 50

Dataset folder structure expected:
    dataset/
    ├── train/
    │   ├── class_0/   ← folder name = disease label
    │   ├── class_1/
    │   └── ...
    └── val/
        ├── class_0/
        ├── class_1/
        └── ...
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torch.optim.lr_scheduler import CosineAnnealingLR

# Import our custom modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.xcnn_model import XCNNModel
from utils.preprocess import get_augmentation_transform, get_val_transform


# ──────────────────────────────────────────────
# TRAINING CONFIGURATION
# ──────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(description="Train XCNN Medical Diagnosis Model")
    parser.add_argument("--data_dir",    type=str,   default="dataset",  help="Path to dataset folder")
    parser.add_argument("--num_classes", type=int,   default=10,         help="Number of disease classes")
    parser.add_argument("--epochs",      type=int,   default=50,         help="Max training epochs")
    parser.add_argument("--batch_size",  type=int,   default=32,         help="Batch size")
    parser.add_argument("--lr",          type=float, default=1e-4,       help="Initial learning rate")
    parser.add_argument("--patience",    type=int,   default=10,         help="Early stopping patience")
    parser.add_argument("--save_path",   type=str,   default="model/xcnn_trained.pth", help="Where to save model")
    return parser.parse_args()


# ──────────────────────────────────────────────
# DATASET LOADER
# ──────────────────────────────────────────────
def load_datasets(data_dir, batch_size):
    """
    Load train and validation datasets from folder structure.
    Returns DataLoaders ready for training.
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir   = os.path.join(data_dir, "val")

    # Apply augmentation to training, clean transform to validation
    train_dataset = datasets.ImageFolder(train_dir, transform=get_augmentation_transform())
    val_dataset   = datasets.ImageFolder(val_dir,   transform=get_val_transform())

    # Print class info
    print(f"\n✓ Classes found ({len(train_dataset.classes)}):")
    for i, cls in enumerate(train_dataset.classes):
        count = sum(1 for _, label in train_dataset.samples if label == i)
        print(f"   [{i}] {cls} → {count} images")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    return train_loader, val_loader, train_dataset.classes


def compute_class_weights(train_dataset, num_classes, device):
    """
    Compute weights for each class to handle imbalanced datasets.
    Rare disease classes get higher weight → model pays more attention to them.
    """
    class_counts = torch.zeros(num_classes)
    for _, label in train_dataset.samples:
        class_counts[label] += 1

    # Weight = total_samples / (num_classes * class_count)
    total = class_counts.sum()
    weights = total / (num_classes * class_counts)
    weights = weights / weights.sum() * num_classes  # normalize

    print(f"\n✓ Class weights (higher = rarer disease):")
    for i, w in enumerate(weights):
        print(f"   Class {i}: {w:.3f}")

    return weights.to(device)


# ──────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

        # Print progress every 10 batches
        if (batch_idx + 1) % 10 == 0:
            running_acc = 100 * correct / total
            print(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(loader)} "
                  f"| Loss: {loss.item():.4f} | Acc: {running_acc:.1f}%")

    avg_loss = total_loss / len(loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs        = model(images)
            loss           = criterion(outputs, labels)

            total_loss += loss.item()
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


# ──────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ──────────────────────────────────────────────
def main():
    args = get_args()

    # ── Device setup ──────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*50}")
    print(f"  XCNN Medical Diagnosis — Training")
    print(f"{'='*50}")
    print(f"  Device     : {device}")
    print(f"  Classes    : {args.num_classes}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Lr         : {args.lr}")
    print(f"{'='*50}\n")

    # ── Load data ─────────────────────────────
    train_loader, val_loader, class_names = load_datasets(args.data_dir, args.batch_size)

    # ── Build model ───────────────────────────
    model = XCNNModel(num_classes=args.num_classes, dropout_rate=0.4)
    model = model.to(device)

    # ── Loss: weighted cross-entropy ──────────
    train_dataset  = train_loader.dataset
    class_weights  = compute_class_weights(train_dataset, args.num_classes, device)
    criterion      = nn.CrossEntropyLoss(weight=class_weights)

    # ── Optimizer: AdamW ──────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # ── LR Scheduler: cosine annealing ────────
    # Gradually reduces learning rate for stable convergence
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Training loop ─────────────────────────
    best_val_acc   = 0.0
    patience_count = 0
    history        = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print("\nStarting training...\n")
    for epoch in range(1, args.epochs + 1):
        print(f"\n── Epoch {epoch}/{args.epochs} ──")

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer,
                                                criterion, device, epoch)
        val_loss, val_acc     = validate(model, val_loader, criterion, device)
        scheduler.step()

        # Save history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"\n  Train → Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"  Val   → Loss: {val_loss:.4f}   | Acc: {val_acc:.2f}%")

        # ── Save best model ───────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_count = 0
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "optimizer":    optimizer.state_dict(),
                "val_acc":      val_acc,
                "class_names":  class_names,
                "num_classes":  args.num_classes,
            }, args.save_path)
            print(f"  ✓ Best model saved! Val Acc: {best_val_acc:.2f}%")
        else:
            patience_count += 1
            print(f"  No improvement ({patience_count}/{args.patience})")

        # ── Early stopping ────────────────────
        if patience_count >= args.patience:
            print(f"\n⚡ Early stopping triggered at epoch {epoch}.")
            break

    print(f"\n{'='*50}")
    print(f"  Training complete!")
    print(f"  Best validation accuracy: {best_val_acc:.2f}%")
    print(f"  Model saved to: {args.save_path}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
