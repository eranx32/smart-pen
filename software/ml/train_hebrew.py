import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter

from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Ensure local import works regardless of working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from model import TinyPenCNN, count_parameters

# Letters whose shape collapses to a vertical stroke when scale-normalized
SIZE_GROUP_SLUGS = ("09_yod", "05_vav", "16_nun_sofit")
SIZE_GROUP_CHARS = ("י", "ו", "ן")
SIZE_GROUP_TOKEN = "|"
SIZE_GROUP_NAME  = "Vertical (Yod/Vav/Nun)"

DEFAULT_MEDIANS_PX = (30.0, 75.0, 120.0)
HEB_REF_BOX_PX     = 120.0  # Used only as fallback if older JSON lacks raw_size_px

RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_BICUBIC  = getattr(Image, "Resampling", Image).BICUBIC


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AddLightNoiseAndNormalize:
    """Apply subtle Gaussian noise and peak-normalize to match smart_pen_canvas.py."""

    def __init__(self, noise_std: float = 0.03):
        self.noise_std = noise_std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.noise_std > 0.0:
            tensor = (tensor + torch.randn_like(tensor) * self.noise_std).clamp(0.0, 1.0)
        peak = tensor.max().item()
        if peak > 0.05:
            tensor = (tensor / peak).clamp(0.0, 1.0)
        return tensor


def rasterize_norm_strokes_pil(norm_strokes) -> Image.Image:
    """
    Re-render normalized vector strokes (in [-1, 1]) into a crisp scale-invariant 28x28 image.
    Matches smart_pen_canvas.py's 4x supersampled rasterizer (inner=76px in 112x112).
    """
    hi = 112
    inner_half = 38.0
    center = hi * 0.5
    stroke_w = 10
    r = stroke_w // 2

    img_hi = Image.new("L", (hi, hi), color=0)
    draw = ImageDraw.Draw(img_hi)

    for s in norm_strokes:
        pts = [
            (int(round(center + x * inner_half)), int(round(center + y * inner_half)))
            for (x, y) in s
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=stroke_w)
            for px, py in pts:
                draw.ellipse((px - r, py - r, px + r, py + r), fill=255)
        elif len(pts) == 1:
            px, py = pts[0]
            draw.ellipse((px - r - 1, py - r - 1, px + r + 1, py + r + 1), fill=255)

    img_mid = img_hi.resize((56, 56), RESAMPLE_BILINEAR)
    return img_mid.resize((28, 28), RESAMPLE_BILINEAR)


def tight_crop_and_center_pil(img: Image.Image) -> Image.Image:
    """Fallback if JSON strokes are missing: tight-crop active ink and fit into 20x20 inside 28x28."""
    mask = img.point(lambda p: 255 if p > 20 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return img

    cropped = img.crop(bbox)
    w, h = cropped.size
    scale = 20.0 / max(w, h, 1)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), RESAMPLE_BICUBIC)

    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(resized, ((28 - new_w) // 2, (28 - new_h) // 2))
    return canvas


def load_scale_invariant_image(png_path: str) -> Image.Image:
    """Prefer crisp vector re-rasterization from sibling JSON; fallback to tight-cropped PNG."""
    json_path = os.path.splitext(png_path)[0] + ".json"
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            strokes = payload.get("strokes")
            if strokes and any(len(s) > 0 for s in strokes):
                return rasterize_norm_strokes_pil(strokes)
        except Exception:
            pass

    with Image.open(png_path) as img:
        return tight_crop_and_center_pil(img.convert("L").copy())


def measure_sample_raw_height_px(png_path: str) -> float:
    """Read physical glyph height in px from JSON raw_size_px, or estimate from scale-preserved PNG."""
    json_path = os.path.splitext(png_path)[0] + ".json"
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            raw_size = payload.get("raw_size_px")
            if isinstance(raw_size, list) and len(raw_size) == 2 and raw_size[1] > 0:
                return float(raw_size[1])
        except Exception:
            pass

    # Fallback: estimate height from 28x28 PNG ink span (22px -> HEB_REF_BOX_PX)
    with Image.open(png_path) as img:
        gray = img.convert("L")
        mask = gray.point(lambda p: 255 if p > 30 else 0)
        bbox = mask.getbbox()
        if bbox is not None:
            span_y = bbox[3] - bbox[1]
            return span_y * (HEB_REF_BOX_PX / 22.0)
    return 0.0


class HebrewHandwritingDataset(Dataset):
    """In-memory scale-invariant 28x28 grayscale dataset with virtual epoch expansion."""

    def __init__(self, samples, transform=None, repeats: int = 1):
        self.transform = transform
        self.repeats = max(1, repeats)
        self.items = [(load_scale_invariant_image(path), label) for path, label in samples]

    def __len__(self) -> int:
        return len(self.items) * self.repeats

    def __getitem__(self, idx: int):
        img, label = self.items[idx % len(self.items)]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def load_hebrew_samples(dataset_dir: str, val_ratio: float, seed: int):
    """
    Load classes.json, merge Yod/Vav/Nun Sofit into a single vertical-stroke CNN shape class,
    and collect their physical heights to calibrate the size router.
    """
    meta_path = os.path.join(dataset_dir, "classes.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(
            f"Could not find {meta_path}. Run software/ml/collect_hebrew.py first."
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    rng = random.Random(seed)
    active_classes = []
    active_names = []
    train_samples = []
    val_samples = []
    missing_letters = []

    size_group_class_idx = None
    size_train_heights = {slug: [] for slug in SIZE_GROUP_SLUGS}
    size_val_records = []  # List of (true_char, raw_h) for router validation

    for entry in meta:
        slug = entry["slug"]
        char = entry["char"]
        name = entry["name"]
        folder = os.path.join(dataset_dir, slug)

        pngs = []
        if os.path.isdir(folder):
            pngs = sorted(
                os.path.join(folder, fn)
                for fn in os.listdir(folder)
                if fn.lower().endswith(".png")
            )

        if len(pngs) == 0:
            missing_letters.append(name)
            continue

        is_size_letter = slug in SIZE_GROUP_SLUGS
        if is_size_letter:
            if size_group_class_idx is None:
                size_group_class_idx = len(active_classes)
                active_classes.append(SIZE_GROUP_TOKEN)
                active_names.append(SIZE_GROUP_NAME)
            class_idx = size_group_class_idx
        else:
            class_idx = len(active_classes)
            active_classes.append(char)
            active_names.append(name)

        rng.shuffle(pngs)
        if len(pngs) == 1:
            n_val = 0
        else:
            n_val = max(1, int(round(len(pngs) * val_ratio)))
            n_val = min(n_val, len(pngs) - 1)

        val_pngs = pngs[:n_val]
        train_pngs = pngs[n_val:]

        for p in val_pngs:
            val_samples.append((p, class_idx))
            if is_size_letter:
                h = measure_sample_raw_height_px(p)
                if h > 0:
                    size_val_records.append((char, h))

        for p in train_pngs:
            train_samples.append((p, class_idx))
            if is_size_letter:
                h = measure_sample_raw_height_px(p)
                if h > 0:
                    size_train_heights[slug].append(h)

    if not active_classes:
        raise RuntimeError(f"No PNG samples found inside {dataset_dir}.")

    if missing_letters:
        print(f"Warning: {len(missing_letters)} letters have 0 samples and will be skipped:")
        print(f"  {', '.join(missing_letters)}")

    return (
        active_classes,
        active_names,
        train_samples,
        val_samples,
        size_group_class_idx is not None,
        size_train_heights,
        size_val_records,
    )


def build_size_router_config(size_train_heights, override_t1=None, override_t2=None):
    """Compute height thresholds separating Yod < Vav < Nun Sofit from training samples."""
    medians = []
    for slug, fallback_med in zip(SIZE_GROUP_SLUGS, DEFAULT_MEDIANS_PX):
        hs = size_train_heights.get(slug, [])
        medians.append(round(statistics.median(hs), 1) if hs else fallback_med)

    if medians[0] < medians[1] < medians[2]:
        t1 = round(0.5 * (medians[0] + medians[1]), 1)
        t2 = round(0.5 * (medians[1] + medians[2]), 1)
        source = "auto-calibrated from collected samples"
    else:
        print(
            f"Warning: measured medians {medians} are not strictly increasing "
            f"(Yod < Vav < Nun Sofit). Falling back to default guide thresholds."
        )
        medians = list(DEFAULT_MEDIANS_PX)
        t1 = round(0.5 * (medians[0] + medians[1]), 1)
        t2 = round(0.5 * (medians[1] + medians[2]), 1)
        source = "default guide fallback"

    if override_t1 is not None:
        t1 = float(override_t1)
        source = "manual override"
    if override_t2 is not None:
        t2 = float(override_t2)
        source = "manual override"

    print(
        f"Size Router ({source}): "
        f"Medians Yod={medians[0]}px, Vav={medians[1]}px, NunSofit={medians[2]}px | "
        f"Thresholds: <{t1}px -> Yod | {t1}..{t2}px -> Vav | >={t2}px -> NunSofit"
    )
    return {
        "token": SIZE_GROUP_TOKEN,
        "labels": list(SIZE_GROUP_CHARS),
        "thresholds_px": [t1, t2],
        "medians_px": medians,
    }


def save_sanity_grid(dataset: Dataset, class_names, out_path: str):
    """Save a 4x4 grid of scale-normalized augmented samples to visually verify quality."""
    grid = Image.new("L", (28 * 4, 28 * 4), color=0)
    shown_names = []
    count = min(16, len(dataset))
    for i in range(count):
        tensor_img, label = dataset[i]
        arr = (tensor_img.squeeze(0).clamp(0, 1) * 255).byte().numpy()
        tile = Image.fromarray(arr)
        r, c = divmod(i, 4)
        grid.paste(tile, (c * 28, r * 28))
        shown_names.append(class_names[label])

    grid.resize((224, 224), Image.NEAREST).save(out_path)
    print(f"Saved scale-normalized sample preview -> {out_path}")
    print(f"Preview labels: {', '.join(shown_names)}")


def load_pretrained_backbone(model: TinyPenCNN, base_ckpt_path: str, device: torch.device) -> bool:
    """Transfer convolutional feature weights from the EMNIST/MNIST checkpoint."""
    if not base_ckpt_path or not os.path.isfile(base_ckpt_path):
        print(f"Pretrained base model not found ({base_ckpt_path}) -> training from scratch.")
        return False

    ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    base_state = ckpt.get("model_state", {})

    backbone_state = {
        k: v for k, v in base_state.items()
        if k.startswith("features.") and k in model.state_dict()
        and model.state_dict()[k].shape == v.shape
    }

    missing, _ = model.load_state_dict(backbone_state, strict=False)
    print(
        f"Transfer Learning: loaded {len(backbone_state)} backbone tensors from "
        f"{os.path.basename(base_ckpt_path)} (fresh classifier head: {len(missing)} tensors)."
    )
    return len(backbone_state) > 0


def set_backbone_frozen(model: TinyPenCNN, frozen: bool):
    for param in model.features.parameters():
        param.requires_grad = not frozen


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Return (val_loss, val_acc_pct, confused_pairs_counter)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    confusions = Counter()

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            preds = logits.argmax(dim=1)

            total_loss += loss.item() * x.size(0)
            correct += (preds == y).sum().item()
            total += y.size(0)

            for true_i, pred_i in zip(y.tolist(), preds.tolist()):
                if true_i != pred_i:
                    confusions[(true_i, pred_i)] += 1

    avg_loss = total_loss / max(total, 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc, confusions


def main():
    parser = argparse.ArgumentParser(description="Train Scale-Invariant Hebrew TinyPenCNN + Size Router")
    parser.add_argument("--data", default=os.path.join(SCRIPT_DIR, "hebrew_dataset"),
                        help="Path to collected Hebrew dataset folder")
    parser.add_argument("--base-model", default=os.path.join(SCRIPT_DIR, "..", "models", "tiny_pen_cnn.pt"),
                        help="Pretrained EMNIST/MNIST checkpoint for Transfer Learning")
    parser.add_argument("--out", default=os.path.join(SCRIPT_DIR, "..", "models", "tiny_pen_hebrew_cnn.pt"),
                        help="Output path for trained Hebrew checkpoint")
    parser.add_argument("--epochs", type=int, default=45, help="Total training epochs (default: 45)")
    parser.add_argument("--freeze-epochs", type=int, default=8,
                        help="Warmup epochs with frozen backbone (default: 8)")
    parser.add_argument("--repeats", type=int, default=4,
                        help="Augmented passes per epoch over training images (default: 4)")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size (default: 32)")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation split ratio (default: 0.20)")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Classifier learning rate (default: 1.5e-3)")
    parser.add_argument("--t-yod-vav", type=float, default=22.0,
                        help="Height threshold in px for Yod vs Vav (default: 22.0 for 50px cell)")
    parser.add_argument("--t-vav-nun", type=float, default=38.0,
                        help="Height threshold in px for Vav vs Nun Sofit (default: 38.0 for 50px cell)")
    parser.add_argument("--auto-thresholds", action="store_true",
                        help="Compute thresholds from dataset medians instead of fixed cell defaults")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin = (device.type == "cuda")

    dataset_dir = os.path.abspath(args.data)
    base_model_path = os.path.abspath(args.base_model)
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    (
        classes,
        class_names,
        train_samples,
        val_samples,
        has_size_group,
        size_train_heights,
        size_val_records,
    ) = load_hebrew_samples(dataset_dir, args.val_ratio, args.seed)

    print(
        f"Device: {device} | CNN Shape Classes: {len(classes)} | "
        f"Train: {len(train_samples)} imgs | Val: {len(val_samples)} imgs"
    )

    size_group_cfg = None
    if has_size_group:
        t1 = None if args.auto_thresholds else args.t_yod_vav
        t2 = None if args.auto_thresholds else args.t_vav_nun
        size_group_cfg = build_size_router_config(size_train_heights, t1, t2)

    # All 25 shape classes are now scale-invariant; standard handwriting augmentations apply cleanly
    train_tf = transforms.Compose([
        transforms.RandomAffine(
            degrees=12,
            translate=(0.10, 0.10),
            scale=(0.85, 1.12),
            shear=8,
            fill=0,
        ),
        transforms.RandomPerspective(distortion_scale=0.14, p=0.35, fill=0),
        transforms.ToTensor(),
        AddLightNoiseAndNormalize(noise_std=0.025),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        AddLightNoiseAndNormalize(noise_std=0.0),
    ])

    train_ds = HebrewHandwritingDataset(train_samples, transform=train_tf, repeats=args.repeats)
    val_ds = HebrewHandwritingDataset(val_samples, transform=val_tf, repeats=1)

    sanity_path = os.path.join(os.path.dirname(out_path), "hebrew_sanity_check.png")
    save_sanity_grid(train_ds, class_names, sanity_path)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=use_pin)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=use_pin)

    model = TinyPenCNN(num_classes=len(classes)).to(device)
    print(f"Model: TinyPenCNN | Parameters: {count_parameters(model):,}")

    has_pretrained = load_pretrained_backbone(model, base_model_path, device)
    freeze_epochs = min(args.freeze_epochs, args.epochs - 1) if has_pretrained else 0

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    if freeze_epochs > 0:
        set_backbone_frozen(model, True)
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr * 2.0, weight_decay=1e-4)
        scheduler = None
        print(f"Phase 1 (Epochs 1..{freeze_epochs}): Warming up classifier head with frozen backbone...")
    else:
        set_backbone_frozen(model, False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = -1.0
    best_loss = float("inf")
    best_confusions = Counter()

    for epoch in range(1, args.epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            set_backbone_frozen(model, False)
            remaining = args.epochs - freeze_epochs
            optimizer = torch.optim.AdamW([
                {"params": model.features.parameters(),   "lr": args.lr * 0.25},
                {"params": model.classifier.parameters(), "lr": args.lr},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(remaining, 1))
            print(f"Phase 2 (Epochs {epoch}..{args.epochs}): Unfreezing backbone for full fine-tuning...")

        t0 = time.time()
        model.train()
        if freeze_epochs > 0 and epoch <= freeze_epochs:
            model.features.eval()

        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(len(train_ds), 1)
        val_loss, val_acc, confusions = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0

        marker = ""
        is_better = (val_acc > best_acc) or (val_acc == best_acc and val_loss < best_loss)
        if is_better:
            best_acc = val_acc
            best_loss = val_loss
            best_confusions = confusions
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "class_names": class_names,
                "dataset": "hebrew_custom_scale_inv",
                "test_acc": best_acc,
                "size_group": size_group_cfg,
            }, out_path)
            marker = "  <-- saved best"

        print(
            f"Epoch {epoch:02d}/{args.epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}% | {dt:.1f}s{marker}"
        )

    print(f"\nDone! Best CNN Shape Val Accuracy: {best_acc:.2f}% | Saved -> {out_path}")

    # Validate the height router separately on Yod / Vav / Nun Sofit validation samples
    if size_group_cfg and size_val_records:
        t1, t2 = size_group_cfg["thresholds_px"]
        labels = size_group_cfg["labels"]
        ok = 0
        for true_ch, h in size_val_records:
            pred_ch = labels[0] if h < t1 else (labels[1] if h < t2 else labels[2])
            if pred_ch == true_ch:
                ok += 1
        router_acc = 100.0 * ok / len(size_val_records)
        print(f"Height Router Val Accuracy (Yod/Vav/Nun Sofit): {router_acc:.1f}% ({ok}/{len(size_val_records)})")

    if best_confusions:
        print("\nMost confused shape pairs on validation set (consider collecting +5 samples for these):")
        for (true_i, pred_i), cnt in best_confusions.most_common(8):
            print(f"  True: {class_names[true_i]:<22} -> Pred: {class_names[pred_i]:<22} ({cnt}x)")
    else:
        print("\nZero shape confusions on the validation set!")


if __name__ == "__main__":
    main()