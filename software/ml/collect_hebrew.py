import argparse
import json
import math
import os
import sys
import time
import numpy as np
from PIL import Image
import pygame
import serial

# ============================================================
# Default Configuration
# ============================================================
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "hebrew_dataset")

DEFAULT_PORT = "COM11"
BAUD_RATE    = 115200

WIDTH, HEIGHT = 1000, 760
HUD_HEIGHT    = 54
SCALE_X       = 100.0
SCALE_Y       = 100.0

# Must match HEB_REF_BOX_PX in software/smart_pen_canvas.py
HEB_REF_BOX_PX    = 120.0  # Tall-letter reference height (e.g., Nun Sofit / Lamed)
HEB_STD_BAND_PX   = 75.0   # Standard letter height guide (e.g., Bet, Vav, Alef)
HEB_SHORT_BAND_PX = 30.0   # Short letter height guide (e.g., Yod)

CHAR_COMMIT_DELAY = 0.65
MIN_STROKE_LEN    = 2.0

# Drawing pad rectangle (right side of the window)
PAD_RECT = pygame.Rect(350, 90, 600, 600)

# 27 Hebrew classes (22 standard + 5 final forms), using ASCII folder slugs for OS path safety
HEBREW_CLASSES = [
    ("00_alef",        "א", "Alef"),
    ("01_bet",         "ב", "Bet"),
    ("02_gimel",       "ג", "Gimel"),
    ("03_dalet",       "ד", "Dalet"),
    ("04_he",          "ה", "He"),
    ("05_vav",         "ו", "Vav"),
    ("06_zayin",       "ז", "Zayin"),
    ("07_het",         "ח", "Het"),
    ("08_tet",         "ט", "Tet"),
    ("09_yod",         "י", "Yod"),
    ("10_kaf",         "כ", "Kaf"),
    ("11_kaf_sofit",   "ך", "Kaf Sofit"),
    ("12_lamed",       "ל", "Lamed"),
    ("13_mem",         "מ", "Mem"),
    ("14_mem_sofit",   "ם", "Mem Sofit"),
    ("15_nun",         "נ", "Nun"),
    ("16_nun_sofit",   "ן", "Nun Sofit"),
    ("17_samekh",      "ס", "Samekh"),
    ("18_ayin",        "ע", "Ayin"),
    ("19_pe",          "פ", "Pe"),
    ("20_pe_sofit",    "ף", "Pe Sofit"),
    ("21_tsadi",       "צ", "Tsadi"),
    ("22_tsadi_sofit", "ץ", "Tsadi Sofit"),
    ("23_qof",         "ק", "Qof"),
    ("24_resh",        "ר", "Resh"),
    ("25_shin",        "ש", "Shin"),
    ("26_tav",         "ת", "Tav"),
]


# ============================================================
# Geometry & Scale-Preserving Rasterization
# ============================================================
def get_strokes_bbox(strokes):
    xs = [pt[0] for s in strokes for pt in s]
    ys = [pt[1] for s in strokes for pt in s]
    return min(xs), min(ys), max(xs), max(ys)


def stroke_path_length(pts):
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(pts)):
        total += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    return total


def normalize_raw_strokes(strokes):
    """Normalize stroke coordinates into [-1, 1] preserving aspect ratio for future 1D-CNN."""
    min_x, min_y, max_x, max_y = get_strokes_bbox(strokes)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    half_span = max((max_x - min_x) * 0.5, (max_y - min_y) * 0.5, 1.0)

    out = []
    for s in strokes:
        out.append([
            [round((x - cx) / half_span, 4), round((y - cy) / half_span, 4)]
            for (x, y) in s
        ])
    return out


def rasterize_strokes_to_28x28(strokes, preserve_scale=True, ref_box_px=HEB_REF_BOX_PX):
    """
    Render raw strokes into a 28x28 grayscale surface and uint8 array.
    When preserve_scale=True (Hebrew), tiny letters like Yod stay small and
    tall letters like Nun Sofit stay tall relative to ref_box_px.
    """
    hi_size = 112
    inner = 88.0 if preserve_scale else 76.0
    surf_hi = pygame.Surface((hi_size, hi_size))
    surf_hi.fill((0, 0, 0))

    min_x, min_y, max_x, max_y = get_strokes_bbox(strokes)
    w = max_x - min_x
    h = max_y - min_y
    raw_cx = (min_x + max_x) * 0.5
    raw_cy = (min_y + max_y) * 0.5

    max_dim = max(w, h, 1.0)
    effective_dim = max(max_dim, ref_box_px) if preserve_scale else max_dim
    scale = inner / effective_dim
    center = hi_size * 0.5

    # Consistent stroke width in 28x28 space (~2.5px) regardless of glyph size
    stroke_w = 10
    radius = stroke_w // 2

    for s in strokes:
        pts = [
            (center + (x - raw_cx) * scale, center + (y - raw_cy) * scale)
            for (x, y) in s
        ]
        if len(pts) >= 2:
            pygame.draw.lines(surf_hi, (255, 255, 255), False, pts, stroke_w)
            for p in pts:
                pygame.draw.circle(surf_hi, (255, 255, 255), (int(p[0]), int(p[1])), radius)
        elif len(pts) == 1:
            pygame.draw.circle(surf_hi, (255, 255, 255), (int(pts[0][0]), int(pts[0][1])), radius + 1)

    surf_mid = pygame.transform.smoothscale(surf_hi, (56, 56))
    surf_28 = pygame.transform.smoothscale(surf_mid, (28, 28))

    to_bytes_fn = getattr(pygame.image, "tobytes", pygame.image.tostring)
    raw_bytes = to_bytes_fn(surf_28, "RGB")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(28, 28, 3)[:, :, 0].astype(np.float32)

    peak = float(arr.max())
    if peak > 12.0:
        arr = np.clip((arr / peak) * 255.0, 0.0, 255.0)

    return surf_28, arr.astype(np.uint8)


def draw_stroke_list(surface, strokes, color, width=4):
    for pts in strokes:
        if len(pts) >= 2:
            pygame.draw.lines(surface, color, False, pts, width)
        elif len(pts) == 1:
            pygame.draw.circle(surface, color, (int(pts[0][0]), int(pts[0][1])), max(2, width // 2))


# ============================================================
# Dataset Storage & Filter Helpers
# ============================================================
def ensure_dataset_structure(out_dir: str):
    """Create class subdirectories and write classes.json metadata."""
    os.makedirs(out_dir, exist_ok=True)
    meta = []
    for idx, (slug, char, name) in enumerate(HEBREW_CLASSES):
        os.makedirs(os.path.join(out_dir, slug), exist_ok=True)
        meta.append({"id": idx, "slug": slug, "char": char, "name": name})

    meta_path = os.path.join(out_dir, "classes.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def resolve_letter_filter(letters_arg: str):
    """Parse comma-separated letter names, slugs, or Hebrew chars into class indices."""
    if not letters_arg:
        return list(range(len(HEBREW_CLASSES)))

    lookup = {}
    for idx, (slug, char, name) in enumerate(HEBREW_CLASSES):
        short_slug = slug.split("_", 1)[1].lower()
        lookup[slug.lower()] = idx
        lookup[short_slug] = idx
        lookup[name.lower()] = idx
        lookup[name.lower().replace(" ", "_")] = idx
        lookup[char] = idx

    selected = []
    for raw_tok in letters_arg.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        key = tok if tok in lookup else tok.lower().replace(" ", "_")
        if key not in lookup:
            valid = ", ".join(s.split("_", 1)[1] for s, _, _ in HEBREW_CLASSES)
            raise ValueError(f"Unknown letter '{tok}'. Valid options: {valid}")
        idx = lookup[key]
        if idx not in selected:
            selected.append(idx)

    if not selected:
        return list(range(len(HEBREW_CLASSES)))
    return selected


def reset_selected_folders(out_dir: str, indices):
    """Delete existing PNG/JSON files ONLY for explicitly selected classes."""
    removed = 0
    for idx in indices:
        slug = HEBREW_CLASSES[idx][0]
        folder = os.path.join(out_dir, slug)
        if not os.path.isdir(folder):
            continue
        for fn in os.listdir(folder):
            if fn.lower().endswith((".png", ".json")):
                os.remove(os.path.join(folder, fn))
                removed += 1
    print(f"[RESET] Cleared {removed} old files across {len(indices)} selected letter(s).")


def count_existing_samples(out_dir: str):
    counts = []
    for slug, _, _ in HEBREW_CLASSES:
        folder = os.path.join(out_dir, slug)
        if os.path.isdir(folder):
            n = sum(1 for fn in os.listdir(folder) if fn.lower().endswith(".png"))
        else:
            n = 0
        counts.append(n)
    return counts


def find_next_incomplete_pos(active_indices, counts, goals, start_pos=0):
    n = len(active_indices)
    for offset in range(n):
        pos = (start_pos + offset) % n
        idx = active_indices[pos]
        if counts[idx] < goals[idx]:
            return pos
    return start_pos


# ============================================================
# Main Application
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Smart Pen Hebrew Handwriting Data Collector")
    parser.add_argument("--port", default=DEFAULT_PORT, help="Serial COM port (default: COM11)")
    parser.add_argument("--baud", type=int, default=BAUD_RATE, help="Serial baud rate (default: 115200)")
    parser.add_argument("--sim", action="store_true", help="Collect using mouse simulation instead of ESP32")
    parser.add_argument("--target", type=int, default=15, help="Total target samples per letter (default: 15)")
    parser.add_argument("--add", type=int, default=None,
                        help="Add N NEW samples on top of existing files for each active letter")
    parser.add_argument("--letters", default="",
                        help="Comma-separated subset, e.g. 'yod,vav,nun_sofit' or 'he,het,dalet,tsadi'")
    parser.add_argument("--reset", action="store_true",
                        help="Clear existing files ONLY for letters specified via --letters before starting")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Dataset output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    ensure_dataset_structure(out_dir)

    if args.reset and not args.letters.strip():
        print("Safety check: --reset requires --letters so you cannot wipe all 27 letters by accident.")
        sys.exit(1)

    try:
        active_indices = resolve_letter_filter(args.letters)
    except ValueError as e:
        print(f"Argument Error: {e}")
        sys.exit(1)

    if args.reset:
        reset_selected_folders(out_dir, active_indices)

    ser = None
    if not args.sim:
        try:
            ser = serial.Serial(args.port, args.baud, timeout=0)
            ser.reset_input_buffer()
        except Exception as e:
            print(f"Serial Error ({args.port}): {e}")
            print("Tip: Run with --sim to test the collector with your mouse.")
            sys.exit(1)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Smart Pen - Hebrew Data Collector (Scale-Preserving)")

    hud_font    = pygame.font.SysFont("consolas", 15)
    small_font  = pygame.font.SysFont("consolas", 13)
    label_font  = pygame.font.SysFont("segoeui", 24, bold=True)
    big_he_font = pygame.font.SysFont("arial", 135, bold=True)
    clock = pygame.time.Clock()

    counts = count_existing_samples(out_dir)
    if args.add is not None:
        goals = {idx: counts[idx] + max(1, args.add) for idx in active_indices}
    else:
        goals = {idx: max(1, args.target) for idx in active_indices}

    active_pos = find_next_incomplete_pos(active_indices, counts, goals, 0)

    active_strokes = []
    is_drawing = False
    last_pen_up_time = None
    commit_delay = CHAR_COMMIT_DELAY
    auto_center = True

    saved_history = []
    last_saved_preview = None
    last_saved_info = "Write inside the guide lines"
    flash_until = 0.0

    # Vertical guide line positions inside PAD_RECT (matching HEB_REF_BOX_PX = 120px)
    guide_top_y   = PAD_RECT.centery - int(HEB_STD_BAND_PX * 0.6)  # Top of writing line
    guide_short_y = guide_top_y + int(HEB_SHORT_BAND_PX)           # Yod bottom (~30px)
    guide_base_y  = guide_top_y + int(HEB_STD_BAND_PX)             # Normal baseline (~75px)
    guide_desc_y  = guide_top_y + int(HEB_REF_BOX_PX)              # Sofit descender (~120px)

    cursor_x, cursor_y = float(PAD_RECT.centerx), float((guide_top_y + guide_base_y) * 0.5)
    last_val_x = None
    last_val_y = None

    def recenter_cursor():
        nonlocal cursor_x, cursor_y
        cursor_x = float(PAD_RECT.centerx)
        cursor_y = float((guide_top_y + guide_base_y) * 0.5)

    def save_active_sample(now):
        nonlocal active_strokes, last_pen_up_time, active_pos
        nonlocal last_saved_preview, last_saved_info, flash_until

        valid_strokes = [s for s in active_strokes if len(s) >= 1]
        if not valid_strokes:
            active_strokes = []
            last_pen_up_time = None
            return

        if len(valid_strokes) > 1:
            filtered = [s for s in valid_strokes if stroke_path_length(s) >= MIN_STROKE_LEN]
            if filtered:
                valid_strokes = filtered

        # Allow small valid letters like Yod, while still filtering 1-pixel bounce clicks
        total_len = sum(stroke_path_length(s) for s in valid_strokes)
        if total_len < 6.0:
            active_strokes = []
            last_pen_up_time = None
            return

        class_idx = active_indices[active_pos]
        slug, char, name = HEBREW_CLASSES[class_idx]
        min_x, min_y, max_x, max_y = get_strokes_bbox(valid_strokes)
        raw_w = round(max_x - min_x, 1)
        raw_h = round(max_y - min_y, 1)

        surf_28, arr_28 = rasterize_strokes_to_28x28(valid_strokes, preserve_scale=True)

        stamp = int(now * 1000)
        base_name = f"{slug}_{stamp}"
        folder = os.path.join(out_dir, slug)
        png_path = os.path.join(folder, f"{base_name}.png")
        json_path = os.path.join(folder, f"{base_name}.json")

        Image.fromarray(arr_28).save(png_path)

        payload = {
            "class_id": class_idx,
            "slug": slug,
            "char": char,
            "name": name,
            "raw_size_px": [raw_w, raw_h],
            "ref_box_px": HEB_REF_BOX_PX,
            "strokes": normalize_raw_strokes(valid_strokes),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

        counts[class_idx] += 1
        saved_history.append((active_pos, class_idx, png_path, json_path))
        last_saved_preview = surf_28
        last_saved_info = f"{name} ({counts[class_idx]}/{goals[class_idx]}) H:{raw_h:.0f}px"
        flash_until = now + 0.18
        print(f"[SAVED] {name} ({slug}) -> {counts[class_idx]}/{goals[class_idx]} | raw WxH = {raw_w:.0f}x{raw_h:.0f} px")

        # Auto-advance to the next incomplete letter in active_indices
        if counts[class_idx] >= goals[class_idx]:
            next_pos = find_next_incomplete_pos(active_indices, counts, goals, (active_pos + 1) % len(active_indices))
            if next_pos != active_pos:
                active_pos = next_pos
                print(f"--> Moving to next letter: {HEBREW_CLASSES[active_indices[active_pos]][2]}")

        active_strokes = []
        last_pen_up_time = None
        if auto_center and not args.sim:
            recenter_cursor()

    def undo_last_action():
        nonlocal active_strokes, last_pen_up_time, is_drawing
        nonlocal active_pos, last_saved_info

        if active_strokes:
            active_strokes = []
            last_pen_up_time = None
            is_drawing = False
            last_saved_info = "Canceled current stroke"
            return

        if saved_history:
            prev_pos, prev_idx, png_path, json_path = saved_history.pop()
            for p in (png_path, json_path):
                if os.path.isfile(p):
                    os.remove(p)
            counts[prev_idx] = max(0, counts[prev_idx] - 1)
            active_pos = prev_pos
            last_saved_info = f"Deleted last {HEBREW_CLASSES[prev_idx][2]}"
            print(f"[UNDO] Removed sample from {HEBREW_CLASSES[prev_idx][2]}")

    def handle_sample(px, py, btn_pressed, now):
        nonlocal is_drawing, last_pen_up_time, active_strokes

        if btn_pressed == 1:
            if not is_drawing:
                active_strokes.append([])
                is_drawing = True
                last_pen_up_time = None
            active_strokes[-1].append((px, py))
        else:
            if is_drawing:
                is_drawing = False
                last_pen_up_time = now

    active_names = ", ".join(HEBREW_CLASSES[i][2] for i in active_indices)
    print(f"Hebrew Data Collector Ready! ({len(active_indices)} active letter(s): {active_names})")
    print(f"Scale reference: Short={HEB_SHORT_BAND_PX:.0f}px | Normal={HEB_STD_BAND_PX:.0f}px | Tall={HEB_REF_BOX_PX:.0f}px")

    running = True
    while running:
        now = time.time()

        # 1. Handle Keyboard & Window Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    if active_strokes:
                        save_active_sample(now)

                elif event.key in (pygame.K_BACKSPACE, pygame.K_z):
                    undo_last_action()

                elif event.key == pygame.K_RIGHT:
                    active_strokes = []
                    last_pen_up_time = None
                    is_drawing = False
                    active_pos = (active_pos + 1) % len(active_indices)

                elif event.key == pygame.K_LEFT:
                    active_strokes = []
                    last_pen_up_time = None
                    is_drawing = False
                    active_pos = (active_pos - 1) % len(active_indices)

                elif event.key == pygame.K_c:
                    recenter_cursor()

                elif event.key == pygame.K_a:
                    auto_center = not auto_center

                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    commit_delay = min(1.50, round(commit_delay + 0.05, 2))
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    commit_delay = max(0.25, round(commit_delay - 0.05, 2))

        # 2. Read Pen or Mouse Input
        if args.sim:
            mx, my = pygame.mouse.get_pos()
            if PAD_RECT.collidepoint(mx, my) or is_drawing:
                cursor_x = float(max(PAD_RECT.left, min(PAD_RECT.right - 1, mx)))
                cursor_y = float(max(PAD_RECT.top, min(PAD_RECT.bottom - 1, my)))
                btn = 1 if pygame.mouse.get_pressed()[0] else 0
                handle_sample(cursor_x, cursor_y, btn, now)
        else:
            while ser.in_waiting > 0:
                try:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if "PosX:" in line and "PosY:" in line and "Btn:" in line:
                        parts = line.split(",")
                        if len(parts) == 3:
                            val_x = float(parts[0].replace("PosX:", ""))
                            val_y = float(parts[1].replace("PosY:", ""))
                            btn_pressed = int(parts[2].replace("Btn:", ""))

                            if last_val_x is None or last_val_y is None:
                                last_val_x = val_x
                                last_val_y = val_y
                                continue

                            dx = val_x - last_val_x
                            dy = val_y - last_val_y
                            last_val_x = val_x
                            last_val_y = val_y

                            cursor_x = max(float(PAD_RECT.left), min(float(PAD_RECT.right - 1), cursor_x + dx * SCALE_X))
                            cursor_y = max(float(PAD_RECT.top), min(float(PAD_RECT.bottom - 1), cursor_y - dy * SCALE_Y))

                            handle_sample(cursor_x, cursor_y, btn_pressed, now)
                except ValueError:
                    pass

        # 3. Auto-save when multi-stroke grace timer completes
        if (not is_drawing) and active_strokes and (last_pen_up_time is not None):
            if (now - last_pen_up_time) >= commit_delay:
                save_active_sample(now)

        # 4. Render UI
        screen.fill((14, 16, 22))

        class_idx = active_indices[active_pos]
        slug, he_char, name = HEBREW_CLASSES[class_idx]
        cur_count = counts[class_idx]
        cur_goal = goals[class_idx]

        done_letters = sum(1 for i in active_indices if counts[i] >= goals[i])
        total_collected = sum(min(counts[i], goals[i]) for i in active_indices)
        total_goal = sum(goals[i] for i in active_indices)

        # Left Info Panel: Target Hebrew Letter Card
        card_rect = pygame.Rect(30, 90, 290, 290)
        pygame.draw.rect(screen, (22, 26, 36), card_rect, border_radius=10)
        pygame.draw.rect(screen, (70, 140, 210), card_rect, 2, border_radius=10)

        header_txt = label_font.render(f"Write: {name}", True, (180, 210, 245))
        screen.blit(header_txt, header_txt.get_rect(centerx=card_rect.centerx, top=card_rect.top + 16))

        he_surf = big_he_font.render(he_char, True, (255, 240, 170))
        screen.blit(he_surf, he_surf.get_rect(center=(card_rect.centerx, card_rect.centery + 10)))

        cnt_color = (90, 240, 150) if cur_count >= cur_goal else (230, 235, 245)
        cnt_txt = label_font.render(f"{cur_count} / {cur_goal}", True, cnt_color)
        screen.blit(cnt_txt, cnt_txt.get_rect(centerx=card_rect.centerx, bottom=card_rect.bottom - 14))

        # Overall Progress Panel
        prog_rect = pygame.Rect(30, 400, 290, 110)
        pygame.draw.rect(screen, (22, 26, 36), prog_rect, border_radius=10)
        pygame.draw.rect(screen, (50, 60, 78), prog_rect, 1, border_radius=10)

        status_line = (
            "ALL TARGETS DONE!"
            if done_letters == len(active_indices)
            else f"Active Done: {done_letters} / {len(active_indices)}"
        )
        status_col = (90, 240, 150) if done_letters == len(active_indices) else (220, 230, 240)
        screen.blit(hud_font.render(status_line, True, status_col), (46, 416))
        screen.blit(hud_font.render(f"Progress: {total_collected} / {total_goal}", True, (170, 185, 205)), (46, 442))

        bar_bg = pygame.Rect(46, 474, 258, 16)
        pygame.draw.rect(screen, (36, 42, 54), bar_bg, border_radius=4)
        fill_w = int(bar_bg.width * min(1.0, total_collected / max(total_goal, 1)))
        pygame.draw.rect(screen, (80, 210, 150), (bar_bg.x, bar_bg.y, fill_w, bar_bg.height), border_radius=4)

        # Last Saved 28x28 Preview Card
        prev_rect = pygame.Rect(30, 530, 290, 160)
        pygame.draw.rect(screen, (22, 26, 36), prev_rect, border_radius=10)
        pygame.draw.rect(screen, (50, 60, 78), prev_rect, 1, border_radius=10)

        screen.blit(small_font.render("Last Saved (28x28 CNN Input):", True, (150, 175, 200)), (46, 544))
        screen.blit(small_font.render(last_saved_info[:35], True, (215, 225, 235)), (46, 662))

        if last_saved_preview is not None:
            scaled = pygame.transform.scale(last_saved_preview, (84, 84))
            screen.blit(scaled, (133, 570))
            pygame.draw.rect(screen, (80, 180, 255), (133, 570, 84, 84), 1)

        # Right Writing Pad
        pad_border = (90, 240, 150) if now < flash_until else (75, 90, 115)
        pygame.draw.rect(screen, (18, 21, 28), PAD_RECT, border_radius=8)
        pygame.draw.rect(screen, pad_border, PAD_RECT, 2, border_radius=8)

        # Shaded standard Hebrew line band (75px) + short (30px) and descender (120px) guides
        band_rect = pygame.Rect(PAD_RECT.left + 2, guide_top_y, PAD_RECT.width - 4, int(HEB_STD_BAND_PX))
        pygame.draw.rect(screen, (24, 30, 42), band_rect)

        pygame.draw.line(screen, (60, 95, 135), (PAD_RECT.left + 8, guide_top_y),   (PAD_RECT.right - 8, guide_top_y), 1)
        pygame.draw.line(screen, (42, 55, 72),  (PAD_RECT.left + 8, guide_short_y), (PAD_RECT.right - 8, guide_short_y), 1)
        pygame.draw.line(screen, (60, 95, 135), (PAD_RECT.left + 8, guide_base_y),  (PAD_RECT.right - 8, guide_base_y), 1)
        pygame.draw.line(screen, (85, 65, 50),  (PAD_RECT.left + 8, guide_desc_y),  (PAD_RECT.right - 8, guide_desc_y), 1)

        screen.blit(small_font.render("Top", True, (95, 130, 170)), (PAD_RECT.left + 10, guide_top_y - 16))
        screen.blit(small_font.render("Yod (30px)", True, (75, 95, 120)), (PAD_RECT.right - 90, guide_short_y - 15))
        screen.blit(small_font.render("Normal Base (75px)", True, (95, 130, 170)), (PAD_RECT.right - 150, guide_base_y + 3))
        screen.blit(small_font.render("Sofit / Long (120px)", True, (145, 115, 85)), (PAD_RECT.right - 164, guide_desc_y + 3))

        # Active strokes + live height readout + countdown bar
        if active_strokes:
            draw_stroke_list(screen, active_strokes, (80, 235, 255), 5)
            _, min_y, _, max_y = get_strokes_bbox(active_strokes)
            live_h = max_y - min_y
            screen.blit(small_font.render(f"Live Height: {live_h:.0f} px", True, (110, 220, 255)),
                        (PAD_RECT.left + 12, PAD_RECT.top + 10))
            if not is_drawing and last_pen_up_time is not None:
                frac = min(1.0, (now - last_pen_up_time) / commit_delay)
                pygame.draw.rect(
                    screen, (80, 235, 255),
                    (PAD_RECT.left + 4, PAD_RECT.bottom - 10, int((PAD_RECT.width - 8) * frac), 6)
                )

        # Live pen cursor
        cursor_color = (0, 255, 120) if is_drawing else (255, 70, 70)
        pygame.draw.circle(screen, cursor_color, (int(cursor_x), int(cursor_y)), 6)

        # Top HUD Bar
        pygame.draw.rect(screen, (22, 26, 34), (0, 0, WIDTH, HUD_HEIGHT))
        pygame.draw.line(screen, (55, 65, 80), (0, HUD_HEIGHT), (WIDTH, HUD_HEIGHT), 1)

        hud_top = (
            f"HEBREW COLLECTOR | {active_pos + 1}/{len(active_indices)} ({name}) | "
            f"DELAY: {commit_delay:.2f}s [+/-] | AUTO-CENTER: {'ON' if auto_center else 'OFF'} [A]"
        )
        hud_bot = "[LEFT/RIGHT] Switch  [ENTER/SPACE] Save Now  [BKSP/Z] Undo/Delete  [C] Center  [ESC] Quit"
        screen.blit(hud_font.render(hud_top, True, (255, 225, 110)), (14, 7))
        screen.blit(small_font.render(hud_bot, True, (150, 165, 185)), (14, 31))

        pygame.display.flip()
        clock.tick(200)

    if ser is not None:
        ser.close()
    pygame.quit()


if __name__ == "__main__":
    main()