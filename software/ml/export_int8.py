import argparse
import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torchvision import datasets, transforms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from model import load_checkpoint

SHIFT_BITS = 24
SHIFT_SCALE = float(1 << SHIFT_BITS)
RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
RESAMPLE_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


# ============================================================
# BatchNorm Folding & Layer Extraction
# ============================================================
def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Mathematically fold BatchNorm2d into Conv2d weights and bias."""
    w = conv.weight.detach().cpu().float()
    b = conv.bias.detach().cpu().float() if conv.bias is not None else torch.zeros(conv.out_channels)

    if bn is None:
        return w.numpy(), b.numpy()

    gamma = bn.weight.detach().cpu().float()
    beta = bn.bias.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    eps = bn.eps

    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    w_folded = w * scale.view(-1, 1, 1, 1)
    b_folded = (b - mean) * scale + beta
    return w_folded.numpy(), b_folded.numpy()


def extract_layers(model: nn.Module):
    """Extract sequential (Conv2d, BatchNorm2d) pairs from features and Linear from classifier."""
    model.eval()
    convs = []
    feat_mods = [m for m in model.features.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]

    i = 0
    while i < len(feat_mods):
        if isinstance(feat_mods[i], nn.Conv2d):
            conv = feat_mods[i]
            bn = feat_mods[i + 1] if (i + 1 < len(feat_mods) and isinstance(feat_mods[i + 1], nn.BatchNorm2d)) else None
            w_f, b_f = fold_conv_bn(conv, bn)
            convs.append({
                "w": w_f,
                "b": b_f,
                "in_c": conv.in_channels,
                "out_c": conv.out_channels,
                "pad": conv.padding[0],
            })
            i += 2 if bn is not None else 1
        else:
            i += 1

    linear = None
    for m in model.classifier.modules():
        if isinstance(m, nn.Linear):
            linear = m
    if len(convs) != 4 or linear is None:
        raise RuntimeError(f"Expected 4 Conv layers and 1 Linear layer, found {len(convs)} convs.")

    fc = {
        "w": linear.weight.detach().cpu().float().numpy(),
        "b": linear.bias.detach().cpu().float().numpy(),
        "in_c": linear.in_features,
        "out_c": linear.out_features,
    }
    return convs, fc


# ============================================================
# Calibration & Evaluation Data Loaders
# ============================================================
def rasterize_norm_strokes_pil(norm_strokes) -> Image.Image:
    hi = 112
    inner_half = 38.0
    center = hi * 0.5
    stroke_w = 10
    r = stroke_w // 2

    img_hi = Image.new("L", (hi, hi), color=0)
    draw = ImageDraw.Draw(img_hi)
    for s in norm_strokes:
        pts = [(int(round(center + x * inner_half)), int(round(center + y * inner_half))) for (x, y) in s]
        if len(pts) >= 2:
            draw.line(pts, fill=255, width=stroke_w)
            for px, py in pts:
                draw.ellipse((px - r, py - r, px + r, py + r), fill=255)
        elif len(pts) == 1:
            px, py = pts[0]
            draw.ellipse((px - r - 1, py - r - 1, px + r + 1, py + r + 1), fill=255)
    return img_hi.resize((56, 56), RESAMPLE_BILINEAR).resize((28, 28), RESAMPLE_BILINEAR)


def load_hebrew_eval_data(dataset_dir: str, classes):
    """Load collected Hebrew samples as (N, 1, 28, 28) uint8 images and label indices."""
    meta_path = os.path.join(dataset_dir, "classes.json")
    if not os.path.isfile(meta_path):
        return None, None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    size_slugs = {"09_yod", "05_vav", "16_nun_sofit"}
    char_to_idx = {c: i for i, c in enumerate(classes)}

    imgs = []
    labels = []
    for entry in meta:
        slug = entry["slug"]
        char = "|" if (slug in size_slugs and "|" in char_to_idx) else entry["char"]
        if char not in char_to_idx:
            continue
        lbl = char_to_idx[char]
        folder = os.path.join(dataset_dir, slug)
        if not os.path.isdir(folder):
            continue

        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(".png"):
                continue
            png_path = os.path.join(folder, fn)
            json_path = os.path.splitext(png_path)[0] + ".json"
            img = None
            if os.path.isfile(json_path):
                try:
                    with open(json_path, "r", encoding="utf-8") as jf:
                        strokes = json.load(jf).get("strokes")
                    if strokes:
                        img = rasterize_norm_strokes_pil(strokes)
                except Exception:
                    img = None
            if img is None:
                with Image.open(png_path) as im:
                    gray = im.convert("L")
                    mask = gray.point(lambda p: 255 if p > 20 else 0)
                    bbox = mask.getbbox()
                    if bbox:
                        crop = gray.crop(bbox)
                        w, h = crop.size
                        s = 20.0 / max(w, h, 1)
                        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
                        img = Image.new("L", (28, 28), 0)
                        img.paste(crop.resize((nw, nh), RESAMPLE_BICUBIC), ((28 - nw) // 2, (28 - nh) // 2))
                    else:
                        img = gray.copy()

            arr = np.array(img, dtype=np.float32)
            peak = float(arr.max())
            if peak > 12.0:
                arr = np.clip((arr / peak) * 255.0, 0.0, 255.0)
            imgs.append(arr.astype(np.uint8)[None, :, :])
            labels.append(lbl)

    if not imgs:
        return None, None
    return np.stack(imgs, axis=0), np.array(labels, dtype=np.int64)


def load_emnist_eval_data(data_dir: str, dataset_name: str, model: nn.Module, max_samples: int = 1000):
    """Load EMNIST or MNIST test images and auto-detect transpose orientation."""
    tf = transforms.ToTensor()
    try:
        if "emnist" in dataset_name.lower():
            ds = datasets.EMNIST(root=data_dir, split="balanced", train=False, download=False, transform=tf)
        else:
            ds = datasets.MNIST(root=data_dir, train=False, download=False, transform=tf)
    except Exception:
        return None, None

    rng = np.random.default_rng(42)
    idxs = rng.choice(len(ds), size=min(max_samples, len(ds)), replace=False)

    raw_imgs = []
    labels = []
    for idx in idxs:
        t, y = ds[int(idx)]
        raw_imgs.append((t.numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
        labels.append(int(y))

    imgs_plain = np.stack(raw_imgs, axis=0)
    imgs_trans = np.transpose(imgs_plain, (0, 1, 3, 2)).copy()
    labels_arr = np.array(labels, dtype=np.int64)

    # Auto-detect whether the checkpoint expects transposed EMNIST images
    model.eval()
    with torch.no_grad():
        probe_n = min(128, len(labels_arr))
        acc_plain = (model(torch.from_numpy(imgs_plain[:probe_n]).float() / 255.0).argmax(1).numpy() == labels_arr[:probe_n]).mean()
        acc_trans = (model(torch.from_numpy(imgs_trans[:probe_n]).float() / 255.0).argmax(1).numpy() == labels_arr[:probe_n]).mean()

    if acc_trans > acc_plain:
        return imgs_trans, labels_arr
    return imgs_plain, labels_arr


# ============================================================
# Quantization & Bit-Exact Integer Simulation
# ============================================================
def conv2d_fp32(x, w, b, pad):
    """Reference float32 Conv2d + ReLU on batch (N, C, H, W)."""
    xt = torch.from_numpy(x).float()
    wt = torch.from_numpy(w).float()
    bt = torch.from_numpy(b).float()
    out = torch.relu(nn.functional.conv2d(xt, wt, bt, padding=pad))
    return out.numpy()


def maxpool2x2(x):
    """Floor-mode 2x2 MaxPool matching PyTorch MaxPool2d(2)."""
    n, c, h, w = x.shape
    oh, ow = h // 2, w // 2
    return x[:, :, :oh * 2, :ow * 2].reshape(n, c, oh, 2, ow, 2).max(axis=(3, 5))


def calibrate_and_quantize(convs, fc, calib_imgs_u8):
    """
    Quantize weights to per-channel symmetric int8 and activations to per-tensor uint8 [0..255].
    Computes Q24 fixed-point requantization multipliers matching tiny_pen_engine.h bit-for-bit.
    """
    x = calib_imgs_u8.astype(np.float32) / 255.0
    in_scale = 1.0 / 255.0
    q_convs = []

    for idx, layer in enumerate(convs):
        out_fp = conv2d_fp32(x, layer["w"], layer["b"], layer["pad"])
        # Use 99.95th percentile so rare outlier spikes don't crush 8-bit resolution
        act_max = float(np.percentile(out_fp, 99.95))
        act_max = max(act_max, 1e-4)
        out_scale = act_max / 255.0

        w = layer["w"]
        b = layer["b"]
        out_c = layer["out_c"]

        w_q = np.zeros_like(w, dtype=np.int8)
        b_q = np.zeros(out_c, dtype=np.int32)
        mult_q = np.zeros(out_c, dtype=np.int32)

        for oc in range(out_c):
            w_max = float(np.max(np.abs(w[oc])))
            w_scale = max(w_max / 127.0, 1e-8)
            w_q[oc] = np.clip(np.round(w[oc] / w_scale), -127, 127).astype(np.int8)
            b_q[oc] = int(np.round(b[oc] / (in_scale * w_scale)))
            eff_scale = (in_scale * w_scale) / out_scale
            m = int(np.round(eff_scale * SHIFT_SCALE))
            if m >= (1 << 31):
                raise OverflowError(f"Q24 multiplier overflow at conv {idx} channel {oc}: {eff_scale}")
            mult_q[oc] = m

        q_convs.append({
            "in_c": layer["in_c"],
            "out_c": out_c,
            "pad": layer["pad"],
            "w_q": w_q,
            "b_q": b_q,
            "mult_q": mult_q,
            "out_scale": out_scale,
        })

        # Advance float activation to next layer (with MaxPool on blocks 0, 1, 2)
        x = maxpool2x2(out_fp) if idx < 3 else out_fp
        in_scale = out_scale

    # Quantize final Linear layer (per-output-channel symmetric int8)
    fc_w = fc["w"]
    fc_b = fc["b"]
    num_classes = fc["out_c"]
    fc_w_q = np.zeros_like(fc_w, dtype=np.int8)
    fc_b_q = np.zeros(num_classes, dtype=np.int32)
    fc_logit_scale = np.zeros(num_classes, dtype=np.float32)

    for oc in range(num_classes):
        w_max = float(np.max(np.abs(fc_w[oc])))
        w_scale = max(w_max / 127.0, 1e-8)
        fc_w_q[oc] = np.clip(np.round(fc_w[oc] / w_scale), -127, 127).astype(np.int8)
        fc_b_q[oc] = int(np.round(fc_b[oc] / (in_scale * w_scale)))
        fc_logit_scale[oc] = np.float32(in_scale * w_scale)

    q_fc = {
        "in_c": fc["in_c"],
        "out_c": num_classes,
        "w_q": fc_w_q,
        "b_q": fc_b_q,
        "logit_scale": fc_logit_scale,
    }
    return q_convs, q_fc


def simulate_int8_batch(q_convs, q_fc, imgs_u8):
    """Bit-exact integer simulation matching firmware/include/tiny_pen_engine.h."""
    x = imgs_u8.astype(np.int32)
    for idx, layer in enumerate(q_convs):
        pad = layer["pad"]
        if pad > 0:
            x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
        else:
            x_pad = x

        # Compute exact int32 conv via PyTorch float64 (exact up to 2^53) for fast batch verification
        acc = nn.functional.conv2d(
            torch.from_numpy(x_pad.astype(np.float64)),
            torch.from_numpy(layer["w_q"].astype(np.float64)),
            torch.from_numpy(layer["b_q"].astype(np.float64)),
            padding=0,
        ).numpy().astype(np.int64)

        # Fused ReLU + Q24 requantization to uint8 [0..255]
        acc = np.maximum(acc, 0)
        mult = layer["mult_q"].astype(np.int64)[None, :, None, None]
        q_out = (acc * mult + (1 << (SHIFT_BITS - 1))) >> SHIFT_BITS
        q_out = np.clip(q_out, 0, 255).astype(np.uint8)

        x = maxpool2x2(q_out).astype(np.int32) if idx < 3 else q_out.astype(np.int32)

    # Flatten (N, 64, 1, 1) -> (N, 64)
    feat = x.reshape(x.shape[0], -1).astype(np.int64)
    fc_acc = feat @ q_fc["w_q"].astype(np.int64).T + q_fc["b_q"].astype(np.int64)[None, :]
    logits = fc_acc.astype(np.float32) * q_fc["logit_scale"][None, :]
    return logits


# ============================================================
# C++ Header Emitter
# ============================================================
def format_c_array(arr, per_line=16, is_float=False):
    flat = arr.reshape(-1)
    lines = []
    for i in range(0, len(flat), per_line):
        chunk = flat[i:i + per_line]
        if is_float:
            vals = ", ".join(f"{float(v):.8e}f" for v in chunk)
        else:
            vals = ", ".join(str(int(v)) for v in chunk)
        lines.append(f"    {vals}")
    return ",\n".join(lines)


def write_cpp_header(out_path, prefix, model_var, classes, q_convs, q_fc, size_group=None):
    guard = f"{prefix.upper()}_H_"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    total_bytes = sum(l["w_q"].size + l["b_q"].size * 4 + l["mult_q"].size * 4 for l in q_convs)
    total_bytes += q_fc["w_q"].size + q_fc["b_q"].size * 4 + q_fc["logit_scale"].size * 4

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"// Auto-generated by software/ml/export_int8.py (~{total_bytes / 1024.0:.1f} KB in Flash)\n")
        f.write(f"#ifndef {guard}\n#define {guard}\n\n")
        f.write('#include "tiny_pen_engine.h"\n\n')

        for idx, l in enumerate(q_convs):
            n = idx + 1
            f.write(f"static const int8_t {prefix}_c{n}_w[{l['w_q'].size}] = {{\n{format_c_array(l['w_q'], 18)}\n}};\n")
            f.write(f"static const int32_t {prefix}_c{n}_b[{l['b_q'].size}] = {{\n{format_c_array(l['b_q'], 12)}\n}};\n")
            f.write(f"static const int32_t {prefix}_c{n}_m[{l['mult_q'].size}] = {{\n{format_c_array(l['mult_q'], 10)}\n}};\n\n")

        f.write(f"static const int8_t {prefix}_fc_w[{q_fc['w_q'].size}] = {{\n{format_c_array(q_fc['w_q'], 18)}\n}};\n")
        f.write(f"static const int32_t {prefix}_fc_b[{q_fc['b_q'].size}] = {{\n{format_c_array(q_fc['b_q'], 12)}\n}};\n")
        f.write(f"static const float {prefix}_fc_s[{q_fc['logit_scale'].size}] = {{\n{format_c_array(q_fc['logit_scale'], 6, is_float=True)}\n}};\n\n")

        escaped_classes = ", ".join(json.dumps(c, ensure_ascii=False) for c in classes)
        f.write(f"static const char* const {prefix}_classes[{len(classes)}] = {{\n    {escaped_classes}\n}};\n\n")

        if size_group:
            has_router = "true"
            tok = json.dumps(size_group["token"], ensure_ascii=False)
            lbls = [json.dumps(x, ensure_ascii=False) for x in size_group["labels"]]
            t1, t2 = size_group["thresholds_px"]
        else:
            has_router = "false"
            tok = '""'
            lbls = ['""', '""', '""']
            t1, t2 = 0.0, 0.0

        f.write(f"static const TinyPenModel {model_var} = {{\n")
        for idx, l in enumerate(q_convs):
            n = idx + 1
            f.write(f"    {{{l['in_c']}, {l['out_c']}, {l['pad']}, {prefix}_c{n}_w, {prefix}_c{n}_b, {prefix}_c{n}_m}},\n")
        f.write(f"    {{{q_fc['in_c']}, {q_fc['out_c']}, {prefix}_fc_w, {prefix}_fc_b, {prefix}_fc_s}},\n")
        f.write(f"    {len(classes)},\n")
        f.write(f"    {prefix}_classes,\n")
        f.write(f"    {has_router}, {tok}, {{{lbls[0]}, {lbls[1]}, {lbls[2]}}}, {t1:.1f}f, {t2:.1f}f\n")
        f.write("};\n\n")
        f.write(f"#endif // {guard}\n")

    print(f"Exported C++ header -> {out_path} ({total_bytes / 1024.0:.1f} KB Flash)")


def export_single_model(ckpt_path, out_header, prefix, model_var, data_dir, hebrew_dir, is_hebrew):
    if not os.path.isfile(ckpt_path):
        print(f"Skipping {ckpt_path} (file not found).")
        return

    print(f"\n=== Exporting {os.path.basename(ckpt_path)} ===")
    device = torch.device("cpu")
    model, classes, dataset_name = load_checkpoint(ckpt_path, device)
    ckpt_meta = torch.load(ckpt_path, map_location=device, weights_only=False)
    size_group = ckpt_meta.get("size_group", None)

    convs, fc = extract_layers(model)

    if is_hebrew:
        imgs_u8, labels = load_hebrew_eval_data(hebrew_dir, classes)
    else:
        imgs_u8, labels = load_emnist_eval_data(data_dir, dataset_name, model, max_samples=1000)

    if imgs_u8 is None:
        print("Warning: dataset not found locally -> using synthetic stroke noise for activation calibration.")
        rng = np.random.default_rng(42)
        imgs_u8 = (rng.random((128, 1, 28, 28)) > 0.85).astype(np.uint8) * 255
        labels = None

    q_convs, q_fc = calibrate_and_quantize(convs, fc, imgs_u8)

    if labels is not None:
        with torch.no_grad():
            fp32_logits = model(torch.from_numpy(imgs_u8).float() / 255.0).numpy()
        int8_logits = simulate_int8_batch(q_convs, q_fc, imgs_u8)

        fp32_acc = 100.0 * (fp32_logits.argmax(axis=1) == labels).mean()
        int8_acc = 100.0 * (int8_logits.argmax(axis=1) == labels).mean()
        agreement = 100.0 * (fp32_logits.argmax(axis=1) == int8_logits.argmax(axis=1)).mean()
        print(
            f"Verification ({len(labels)} samples) | "
            f"FP32 Acc: {fp32_acc:.2f}% | INT8 Acc: {int8_acc:.2f}% | "
            f"Drop: {fp32_acc - int8_acc:+.2f}% | Top-1 Agreement: {agreement:.2f}%"
        )

    write_cpp_header(out_header, prefix, model_var, classes, q_convs, q_fc, size_group=size_group)


def main():
    parser = argparse.ArgumentParser(description="Quantize TinyPenCNN to INT8 and export ESP32-C3 C++ headers")
    parser.add_argument("--en-model", default=os.path.join(SCRIPT_DIR, "..", "models", "tiny_pen_cnn.pt"))
    parser.add_argument("--he-model", default=os.path.join(SCRIPT_DIR, "..", "models", "tiny_pen_hebrew_cnn.pt"))
    parser.add_argument("--data-dir", default=os.path.join(SCRIPT_DIR, "data"))
    parser.add_argument("--hebrew-dir", default=os.path.join(SCRIPT_DIR, "hebrew_dataset"))
    parser.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "..", "..", "firmware", "include"))
    args = parser.parse_args()

    export_single_model(
        os.path.abspath(args.en_model),
        os.path.abspath(os.path.join(args.out_dir, "tiny_pen_weights_en.h")),
        "tp_en",
        "TINY_PEN_MODEL_EN",
        os.path.abspath(args.data_dir),
        os.path.abspath(args.hebrew_dir),
        is_hebrew=False,
    )
    export_single_model(
        os.path.abspath(args.he_model),
        os.path.abspath(os.path.join(args.out_dir, "tiny_pen_weights_he.h")),
        "tp_he",
        "TINY_PEN_MODEL_HE",
        os.path.abspath(args.data_dir),
        os.path.abspath(args.hebrew_dir),
        is_hebrew=True,
    )


if __name__ == "__main__":
    main()