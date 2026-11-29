import argparse
import os
import sys
import time
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import ssl

# Ensure local import works regardless of working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from model import TinyPenCNN, count_parameters


class FixEMNISTOrientation:
    """EMNIST images in torchvision are stored transposed; swap H and W to restore upright view."""

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.transpose(Image.TRANSPOSE)


def save_sanity_grid(dataset, out_path: str):
    """Save a 4x4 preview grid of training samples so you can verify upright orientation."""
    grid = Image.new("L", (28 * 4, 28 * 4), color=0)
    labels = []
    for idx in range(16):
        tensor_img, label = dataset[idx]
        arr = (tensor_img.squeeze(0).clamp(0, 1) * 255).byte().numpy()
        tile = Image.fromarray(arr, mode="L")
        r, c = divmod(idx, 4)
        grid.paste(tile, (c * 28, r * 28))
        labels.append(dataset.classes[label])

    grid.resize((224, 224), Image.NEAREST).save(out_path)
    print(f"Saved orientation sanity check -> {out_path}")
    print(f"Grid labels (row by row): {' '.join(labels)}")


def get_dataloaders(dataset_name: str, data_dir: str, batch_size: int):
    # Bypass expired SSL certificate on NIST's EMNIST mirror (MD5 is still verified)
    ssl._create_default_https_context = ssl._create_unverified_context
    pre_ops = [FixEMNISTOrientation()] if dataset_name == "emnist" else []

    train_tf = transforms.Compose(pre_ops + [
        # Augmentations mimic natural hand tilt, scale variation, and slight slant
        transforms.RandomAffine(
            degrees=12,
            translate=(0.10, 0.10),
            scale=(0.85, 1.12),
            shear=6,
            fill=0,
        ),
        transforms.ToTensor(),
    ])
    test_tf = transforms.Compose(pre_ops + [
        transforms.ToTensor(),
    ])

    if dataset_name == "emnist":
        train_ds = datasets.EMNIST(root=data_dir, split="balanced", train=True, download=True, transform=train_tf)
        test_ds = datasets.EMNIST(root=data_dir, split="balanced", train=False, download=True, transform=test_tf)
    else:
        train_ds = datasets.MNIST(root=data_dir, train=True, download=True, transform=train_tf)
        test_ds = datasets.MNIST(root=data_dir, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    return train_ds, test_ds, train_loader, test_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="Train compact 2D-CNN for Smart Pen recognition")
    parser.add_argument("--dataset", choices=["emnist", "mnist"], default="emnist",
                        help="emnist (47 classes: digits+English) or mnist (10 digits)")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "..", "models", "tiny_pen_cnn.pt"),
                        help="Output path for trained checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = os.path.join(SCRIPT_DIR, "data")
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"Training on device: {device} | Dataset: {args.dataset.upper()}")
    train_ds, test_ds, train_loader, test_loader = get_dataloaders(args.dataset, data_dir, args.batch_size)

    # Save a quick orientation preview image next to the model
    sanity_path = os.path.join(os.path.dirname(out_path), f"{args.dataset}_sanity_check.png")
    save_sanity_grid(test_ds, sanity_path)

    classes = list(train_ds.classes)
    model = TinyPenCNN(num_classes=len(classes)).to(device)
    print(f"Model: TinyPenCNN | Classes: {len(classes)} | Parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        test_acc = evaluate(model, test_loader, device)
        dt = time.time() - t0

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "dataset": args.dataset,
                "test_acc": best_acc,
            }, out_path)
            marker = "  <-- saved best"

        print(f"Epoch {epoch:02d}/{args.epochs} | Loss: {train_loss:.4f} | Test Acc: {test_acc:6.2f}% | {dt:.1f}s{marker}")

    print(f"\nDone! Best Test Accuracy: {best_acc:.2f}% | Checkpoint: {out_path}")


if __name__ == "__main__":
    main()