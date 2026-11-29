import argparse
import math
import os
import sys
import time
import pygame
import serial

# Optional PyTorch inference imports (graceful fallback if not installed yet)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    import torch
    from ml.model import load_checkpoint
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

# ============================================================
# Default Configuration
# ============================================================
DEFAULT_PORT         = "COM11"
BAUD_RATE            = 115200
DEFAULT_MODEL        = os.path.join(SCRIPT_DIR, "models", "tiny_pen_cnn.pt")
DEFAULT_HEBREW_MODEL = os.path.join(SCRIPT_DIR, "models", "tiny_pen_hebrew_cnn.pt")

WIDTH, HEIGHT   = 1000, 800
HUD_HEIGHT      = 54
CELL_SIZE       = 50      # 50x50 px cells -> 20 columns x 15 rows
CELL_PADDING    = 7

BASE_SCALE      = 100.0   # Reference calibration scale for Hebrew height router (22/38px)
SCALE_X         = 125.0   # Snappier drawing sensitivity along X (tunable live with [ / ])
SCALE_Y         = 125.0   # Snappier drawing sensitivity along Y (tunable live with [ / ])
HOVER_GAIN      = 1.25     # Faster gliding when DRAW button is released (moving to next letter)
HEB_REF_BOX_PX  = 120.0   # Optional reference height if preserve_scale=True is ever used

SMOOTH_DRAW_HZ  = 140.0   # Fast exponential chase while writing (silky, <5ms lag)
SMOOTH_HOVER_HZ = 95.0    # Smooth gliding chase while hovering between letters

CHAR_COMMIT_DELAY = 0.55  # Grace timer only when staying inside the merge zone
MERGE_MARGIN_X    = 29    # Tight horizontal margin: starting outside commits previous char immediately
MERGE_MARGIN_Y    = 28    # Slightly looser vertical margin for tall/dotted multi-stroke letters
MIN_STROKE_LEN    = 2.0   # Ignore accidental micro-clicks
MIN_POINT_DIST_PX = 0.75  # Avoid redundant sub-pixel points during 200Hz smoothing
SNAP_ANIM_SEC     = 0.22  # Smooth glide duration into the target grid cell

GRID_COLS = WIDTH // CELL_SIZE
GRID_ROWS = (HEIGHT - HUD_HEIGHT) // CELL_SIZE


# ============================================================
# Geometry, Rasterization & Normalization Helpers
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


def cell_center_px(col, row):
    cx = col * CELL_SIZE + CELL_SIZE * 0.5
    cy = HUD_HEIGHT + row * CELL_SIZE + CELL_SIZE * 0.5
    return cx, cy


def canvas_center_px():
    return WIDTH * 0.5, HUD_HEIGHT + (HEIGHT - HUD_HEIGHT) * 0.5


def normalize_strokes_to_cell(strokes, col, row):
    """Scale and center strokes into (col, row) while preserving aspect ratio."""
    min_x, min_y, max_x, max_y = get_strokes_bbox(strokes)
    w = max_x - min_x
    h = max_y - min_y
    raw_cx = (min_x + max_x) * 0.5
    raw_cy = (min_y + max_y) * 0.5

    inner = CELL_SIZE - 2 * CELL_PADDING
    max_dim = max(w, h, 1.0)
    effective_dim = max(max_dim, CELL_SIZE * 0.45)
    scale = min(inner / effective_dim, 1.15)

    dst_cx, dst_cy = cell_center_px(col, row)

    normalized = []
    for s in strokes:
        norm_pts = [
            (dst_cx + (x - raw_cx) * scale, dst_cy + (y - raw_cy) * scale)
            for (x, y) in s
        ]
        normalized.append(norm_pts)
    return normalized


def rasterize_strokes_to_28x28(strokes, preserve_scale=False, ref_box_px=HEB_REF_BOX_PX):
    """
    Render raw strokes into a 28x28 grayscale surface and tensor.
    Uses 4x supersampling (112x112 -> 56x56 -> 28x28) for clean anti-aliased strokes.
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

    # Thick rounded strokes at 4x resolution -> ~2.5px smooth strokes at 28x28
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

    if not TORCH_AVAILABLE:
        return surf_28, None

    to_bytes_fn = getattr(pygame.image, "tobytes", pygame.image.tostring)
    raw_bytes = to_bytes_fn(surf_28, "RGB")
    img = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).view(28, 28, 3)[:, :, 0].float() / 255.0

    # Normalize peak intensity so thin strokes match training contrast
    peak = img.max().item()
    if peak > 0.05:
        img = (img / peak).clamp(0.0, 1.0)

    tensor = img.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 28, 28)
    return surf_28, tensor


def find_free_spatial_cell(start_col, start_row, direction, occupied):
    """Return (start_col, start_row) if free, else nudge to nearest free cell."""
    col = max(0, min(GRID_COLS - 1, start_col))
    row = max(0, min(GRID_ROWS - 1, start_row))
    if (col, row) not in occupied:
        return col, row

    step = -1 if direction == "RTL" else 1

    c = col + step
    while 0 <= c < GRID_COLS:
        if (c, row) not in occupied:
            return c, row
        c += step

    c = col - step
    while 0 <= c < GRID_COLS:
        if (c, row) not in occupied:
            return c, row
        c -= step

    for r_off in range(1, GRID_ROWS):
        r = (row + r_off) % GRID_ROWS
        col_order = range(GRID_COLS - 1, -1, -1) if direction == "RTL" else range(GRID_COLS)
        for c in col_order:
            if (c, r) not in occupied:
                return c, r

    return col, row


def draw_stroke_list(surface, strokes, color, width=3):
    for pts in strokes:
        if len(pts) >= 2:
            pygame.draw.lines(surface, color, False, pts, width)
        elif len(pts) == 1:
            pygame.draw.circle(surface, color, (int(pts[0][0]), int(pts[0][1])), max(2, width // 2))


# ============================================================
# Multi-Mode CNN Recognizer (ENG/NUM Masking + HEB Size Router)
# ============================================================
class PenRecognizer:
    def __init__(self, en_ckpt_path: str, he_ckpt_path: str = None):
        self.device = torch.device("cpu") if TORCH_AVAILABLE else None

        # Main model (EMNIST / MNIST) for ENG and NUM modes
        self.en_model = None
        self.en_classes = []
        self.en_dataset = "none"
        self.eng_indices = []
        self.num_indices = []

        # Dedicated Hebrew model with optional vertical-stroke height router
        self.he_model = None
        self.he_classes = []
        self.he_size_group = None

        if not TORCH_AVAILABLE:
            print("PyTorch not installed -> running in raw-stroke mode.")
            return

        if en_ckpt_path and os.path.isfile(en_ckpt_path):
            self.en_model, self.en_classes, self.en_dataset = load_checkpoint(en_ckpt_path, self.device)
            self.eng_indices = [i for i, c in enumerate(self.en_classes) if c.isalpha()]
            self.num_indices = [i for i, c in enumerate(self.en_classes) if c.isdigit()]
            print(
                f"Loaded main CNN [{self.en_dataset.upper()}] "
                f"({len(self.eng_indices)} ENG letters, {len(self.num_indices)} NUM digits)"
            )
        else:
            print(f"Main model not found ({en_ckpt_path}) -> ENG/NUM will use raw strokes.")

        if he_ckpt_path and os.path.isfile(he_ckpt_path):
            self.he_model, self.he_classes, _ = load_checkpoint(he_ckpt_path, self.device)
            ckpt_meta = torch.load(he_ckpt_path, map_location=self.device, weights_only=False)
            self.he_size_group = ckpt_meta.get("size_group", None)
            router_info = ""
            if self.he_size_group:
                t1, t2 = self.he_size_group["thresholds_px"]
                router_info = f" + Height Router (<{t1}px / <{t2}px)"
            print(f"Loaded Hebrew CNN ({len(self.he_classes)} shape classes{router_info}) from {he_ckpt_path}")
        else:
            print("Hebrew model not found yet -> HEB mode ready as aligned raw-stroke fallback.")

    @property
    def any_ready(self) -> bool:
        return (self.en_model is not None) or (self.he_model is not None)

    def has_model_for(self, charset_mode: str) -> bool:
        if charset_mode == "ENG":
            return (self.en_model is not None) and (len(self.eng_indices) > 0)
        if charset_mode == "NUM":
            return (self.en_model is not None) and (len(self.num_indices) > 0)
        if charset_mode == "HEB":
            return (self.he_model is not None) and (len(self.he_classes) > 0)
        return False

    def _resolve_hebrew_label(self, raw_label: str, calibrated_h: float) -> str:
        """Map the merged vertical-stroke token '|' to Yod / Vav / Nun Sofit by calibrated height."""
        if not self.he_size_group or raw_label != self.he_size_group.get("token"):
            return raw_label

        t1, t2 = self.he_size_group["thresholds_px"]
        labels = self.he_size_group["labels"]
        if calibrated_h < t1:
            return labels[0]
        if calibrated_h < t2:
            return labels[1]
        return labels[2]

    def predict(self, strokes, charset_mode: str, height_scale_correction: float = 1.0):
        """
        Return (surf_28, top_char, top_conf, top3_list).
        All shapes are scale-normalized to 28x28 for size-invariant CNN recognition,
        while calibrated height disambiguates Yod / Vav / Nun Sofit in HEB mode.
        """
        _, min_y, _, max_y = get_strokes_bbox(strokes)
        calibrated_h = (max_y - min_y) * height_scale_correction

        surf_28, tensor = rasterize_strokes_to_28x28(strokes, preserve_scale=False)
        if tensor is None or not self.has_model_for(charset_mode):
            return surf_28, None, 0.0, []

        if charset_mode == "HEB":
            model = self.he_model
            classes = self.he_classes
            allowed = list(range(len(classes)))
        else:
            model = self.en_model
            classes = self.en_classes
            allowed = self.eng_indices if charset_mode == "ENG" else self.num_indices

        with torch.no_grad():
            logits = model(tensor.to(self.device))
            # Mask out disallowed classes before softmax so probabilities re-normalize cleanly
            masked_logits = torch.full_like(logits, float("-inf"))
            masked_logits[:, allowed] = logits[:, allowed]
            probs = torch.softmax(masked_logits, dim=1)[0]

            k = min(3, len(allowed))
            confs, idxs = torch.topk(probs, k=k)

        top3 = []
        for c, i in zip(confs, idxs):
            ch = classes[i.item()]
            if charset_mode == "HEB":
                ch = self._resolve_hebrew_label(ch, calibrated_h)
            top3.append((ch, c.item()))

        return surf_28, top3[0][0], top3[0][1], top3


# ============================================================
# Animated Committed Glyph (Supports both Raw Strokes & Font)
# ============================================================
class GridGlyph:
    def __init__(self, raw_strokes, col, row, created_at,
                 pred_char=None, pred_conf=0.0, top3=None, surf_28=None, charset_mode="ENG"):
        self.raw_strokes = raw_strokes
        self.target_strokes = normalize_strokes_to_cell(raw_strokes, col, row)
        self.col = col
        self.row = row
        self.created_at = created_at
        self.pred_char = pred_char
        self.pred_conf = pred_conf
        self.top3 = top3 or []
        self.surf_28 = surf_28
        self.charset_mode = charset_mode

    def is_settled(self, now) -> bool:
        return (now - self.created_at) >= SNAP_ANIM_SEC

    def get_display_strokes(self, now):
        elapsed = now - self.created_at
        if elapsed >= SNAP_ANIM_SEC:
            return self.target_strokes

        t = max(0.0, min(1.0, elapsed / SNAP_ANIM_SEC))
        ease = 1.0 - (1.0 - t) ** 3

        blended = []
        for s_raw, s_dst in zip(self.raw_strokes, self.target_strokes):
            pts = [
                (rx + (dx - rx) * ease, ry + (dy - ry) * ease)
                for (rx, ry), (dx, dy) in zip(s_raw, s_dst)
            ]
            blended.append(pts)
        return blended


# ============================================================
# Main Application
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Smart Pen Auto-Aligned Grid Canvas + Multi-Mode CNN")
    parser.add_argument("--port", default=DEFAULT_PORT, help="Serial COM port (default: COM11)")
    parser.add_argument("--baud", type=int, default=BAUD_RATE, help="Serial baud rate (default: 115200)")
    parser.add_argument("--sim", action="store_true", help="Run with mouse simulation instead of ESP32")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to EMNIST/MNIST checkpoint")
    parser.add_argument("--hebrew-model", default=DEFAULT_HEBREW_MODEL, help="Optional path to Hebrew CNN checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    ser = None

    if not args.sim:
        try:
            ser = serial.Serial(args.port, args.baud, timeout=0)
            ser.reset_input_buffer()
        except Exception as e:
            print(f"Serial Error ({args.port}): {e}")
            print("Tip: Run with --sim to test handwriting recognition with your mouse.")
            sys.exit(1)

    recognizer = PenRecognizer(args.model, args.hebrew_model)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Smart Pen - Live AI Handwriting to Font")
    hud_font = pygame.font.SysFont("consolas", 15)
    small_font = pygame.font.SysFont("consolas", 13)
    glyph_font = pygame.font.SysFont("segoeui", 34, bold=True)
    clock = pygame.time.Clock()

    modes = ["TYPEWRITER", "SPATIAL", "FREEHAND"]
    mode_idx = 0

    # Character set / language recognition mode: ENG (letters), NUM (digits), HEB (Hebrew)
    charset_modes = ["ENG", "NUM", "HEB"]
    charset_idx = 0
    if not recognizer.has_model_for("ENG") and recognizer.has_model_for("NUM"):
        charset_idx = 1

    direction = "RTL" if charset_modes[charset_idx] == "HEB" else "LTR"
    render_font_mode = recognizer.any_ready

    grid_col = GRID_COLS - 1 if direction == "RTL" else 0
    grid_row = 0

    glyphs = []
    occupied = {}
    freehand_strokes = []

    active_strokes = []
    is_drawing = False
    last_pen_up_time = None

    # Live cursor and smooth-chase state
    cursor_x, cursor_y = canvas_center_px()
    target_x, target_y = cursor_x, cursor_y
    pen_btn_state = 0
    scale_x, scale_y = SCALE_X, SCALE_Y
    last_frame_time = time.time()
    last_val_x = None
    last_val_y = None
    commit_delay = CHAR_COMMIT_DELAY

    def advance_grid_cursor(steps=1):
        nonlocal grid_col, grid_row
        for _ in range(steps):
            if direction == "RTL":
                grid_col -= 1
                if grid_col < 0:
                    grid_col = GRID_COLS - 1
                    grid_row = (grid_row + 1) % GRID_ROWS
            else:
                grid_col += 1
                if grid_col >= GRID_COLS:
                    grid_col = 0
                    grid_row = (grid_row + 1) % GRID_ROWS

    def new_line_cursor():
        nonlocal grid_col, grid_row
        grid_col = GRID_COLS - 1 if direction == "RTL" else 0
        grid_row = (grid_row + 1) % GRID_ROWS

    def reset_board():
        nonlocal glyphs, occupied, freehand_strokes, active_strokes
        nonlocal grid_col, grid_row, cursor_x, cursor_y, target_x, target_y
        nonlocal is_drawing, last_pen_up_time
        glyphs = []
        occupied = {}
        freehand_strokes = []
        active_strokes = []
        is_drawing = False
        last_pen_up_time = None
        grid_col = GRID_COLS - 1 if direction == "RTL" else 0
        grid_row = 0
        cursor_x, cursor_y = canvas_center_px()
        target_x, target_y = cursor_x, cursor_y

    def commit_active_character(now):
        nonlocal active_strokes, last_pen_up_time, grid_col, grid_row

        valid_strokes = [s for s in active_strokes if len(s) >= 1]
        if not valid_strokes:
            active_strokes = []
            last_pen_up_time = None
            return

        if len(valid_strokes) > 1:
            filtered = [s for s in valid_strokes if stroke_path_length(s) >= MIN_STROKE_LEN]
            if filtered:
                valid_strokes = filtered

        charset_mode = charset_modes[charset_idx]
        # Keep Hebrew Yod/Vav/Nun Sofit height router calibrated regardless of live sensitivity
        h_corr = 1.0 if args.sim else (BASE_SCALE / max(scale_y, 1.0))
        surf_28, pred_char, pred_conf, top3 = recognizer.predict(
            valid_strokes, charset_mode, height_scale_correction=h_corr
        )
        if pred_char is not None:
            _, min_y, _, max_y = get_strokes_bbox(valid_strokes)
            cal_h = (max_y - min_y) * h_corr
            top_str = ", ".join(f"{ch}:{cf*100:.0f}%" for ch, cf in top3)
            print(f"[AI:{charset_mode}] Predicted '{pred_char}' ({pred_conf*100:.1f}%) | H={cal_h:.0f}px | Top-3: {top_str}")

        mode = modes[mode_idx]
        if mode == "TYPEWRITER":
            target_col, target_row = grid_col, grid_row
            if (target_col, target_row) in occupied:
                target_col, target_row = find_free_spatial_cell(target_col, target_row, direction, occupied)

            glyph = GridGlyph(valid_strokes, target_col, target_row, now,
                              pred_char, pred_conf, top3, surf_28, charset_mode)
            glyphs.append(glyph)
            occupied[(target_col, target_row)] = glyph

            grid_col, grid_row = target_col, target_row
            advance_grid_cursor(1)

        elif mode == "SPATIAL":
            min_x, min_y, max_x, max_y = get_strokes_bbox(valid_strokes)
            raw_cx = (min_x + max_x) * 0.5
            raw_cy = (min_y + max_y) * 0.5
            raw_col = int(raw_cx // CELL_SIZE)
            raw_row = int((raw_cy - HUD_HEIGHT) // CELL_SIZE)

            target_col, target_row = find_free_spatial_cell(raw_col, raw_row, direction, occupied)
            glyph = GridGlyph(valid_strokes, target_col, target_row, now,
                              pred_char, pred_conf, top3, surf_28, charset_mode)
            glyphs.append(glyph)
            occupied[(target_col, target_row)] = glyph

        active_strokes = []
        last_pen_up_time = None

    def handle_pen_sample(px, py, btn_pressed, now):
        nonlocal is_drawing, last_pen_up_time, active_strokes

        if modes[mode_idx] == "FREEHAND":
            if btn_pressed == 1:
                if not is_drawing:
                    freehand_strokes.append([])
                    is_drawing = True
                if (
                    not freehand_strokes[-1]
                    or math.hypot(px - freehand_strokes[-1][-1][0], py - freehand_strokes[-1][-1][1]) >= MIN_POINT_DIST_PX
                ):
                    freehand_strokes[-1].append((px, py))
            else:
                is_drawing = False
            return

        if btn_pressed == 1:
            if not is_drawing:
                if active_strokes:
                    min_x, min_y, max_x, max_y = get_strokes_bbox(active_strokes)
                    inside_merge_zone = (
                        (min_x - MERGE_MARGIN_X) <= px <= (max_x + MERGE_MARGIN_X) and
                        (min_y - MERGE_MARGIN_Y) <= py <= (max_y + MERGE_MARGIN_Y)
                    )
                    if not inside_merge_zone:
                        # Immediately commit previous character without waiting for grace timer
                        commit_active_character(now)

                active_strokes.append([])
                is_drawing = True
                last_pen_up_time = None

            # Avoid appending redundant sub-pixel duplicate points during 200Hz smoothing
            if (
                not active_strokes[-1]
                or math.hypot(px - active_strokes[-1][-1][0], py - active_strokes[-1][-1][1]) >= MIN_POINT_DIST_PX
            ):
                active_strokes[-1].append((px, py))
        else:
            if is_drawing:
                is_drawing = False
                last_pen_up_time = now

    print("Smart Pen AI Canvas Ready!")
    print("Keys: [L] ENG/NUM/HEB | [R] Font/Stroke | [M] Mode | [D] LTR/RTL | [[ / ]] Sensitivity | [+/-] Delay | [C] Center | [SPACE] Clear")

    running = True
    while running:
        now = time.time()
        dt = min(0.05, max(1e-4, now - last_frame_time))
        last_frame_time = now

        # 1. Handle Keyboard & Window Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    reset_board()

                elif event.key == pygame.K_l:
                    if active_strokes:
                        commit_active_character(now)
                    charset_idx = (charset_idx + 1) % len(charset_modes)
                    new_charset = charset_modes[charset_idx]
                    direction = "RTL" if new_charset == "HEB" else "LTR"
                    if not glyphs:
                        grid_col = GRID_COLS - 1 if direction == "RTL" else 0
                    print(f"Character Set -> {new_charset} (Direction: {direction})")

                elif event.key == pygame.K_r:
                    if recognizer.any_ready:
                        render_font_mode = not render_font_mode

                elif event.key == pygame.K_m:
                    if active_strokes:
                        commit_active_character(now)
                    mode_idx = (mode_idx + 1) % len(modes)

                elif event.key == pygame.K_d:
                    if active_strokes:
                        commit_active_character(now)
                    direction = "LTR" if direction == "RTL" else "RTL"
                    if not glyphs:
                        grid_col = GRID_COLS - 1 if direction == "RTL" else 0

                elif event.key == pygame.K_TAB:
                    if active_strokes:
                        commit_active_character(now)
                    if modes[mode_idx] == "TYPEWRITER":
                        advance_grid_cursor(1)

                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if active_strokes:
                        commit_active_character(now)
                    if modes[mode_idx] == "TYPEWRITER":
                        new_line_cursor()

                elif event.key == pygame.K_BACKSPACE:
                    if active_strokes:
                        active_strokes = []
                        last_pen_up_time = None
                        is_drawing = False
                    elif glyphs:
                        last_g = glyphs.pop()
                        occupied.pop((last_g.col, last_g.row), None)
                        if modes[mode_idx] == "TYPEWRITER":
                            grid_col, grid_row = last_g.col, last_g.row

                elif event.key == pygame.K_c:
                    cursor_x, cursor_y = canvas_center_px()
                    target_x, target_y = cursor_x, cursor_y

                elif event.key == pygame.K_RIGHTBRACKET:
                    scale_x = min(300.0, scale_x + 15.0)
                    scale_y = min(300.0, scale_y + 15.0)
                    print(f"Sensitivity -> {scale_x:.0f} (Hover: {scale_x * HOVER_GAIN:.0f})")

                elif event.key == pygame.K_LEFTBRACKET:
                    scale_x = max(50.0, scale_x - 15.0)
                    scale_y = max(50.0, scale_y - 15.0)
                    print(f"Sensitivity -> {scale_x:.0f} (Hover: {scale_x * HOVER_GAIN:.0f})")

                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    commit_delay = min(1.50, round(commit_delay + 0.05, 2))

                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    commit_delay = max(0.20, round(commit_delay - 0.05, 2))

        # 2. Read Input Samples with Hover Gain & 50Hz -> 200Hz Smooth Chase
        if args.sim:
            mx, my = pygame.mouse.get_pos()
            my = max(HUD_HEIGHT, min(HEIGHT - 1, my))
            cursor_x, cursor_y = float(mx), float(my)
            target_x, target_y = cursor_x, cursor_y
            btn = 1 if pygame.mouse.get_pressed()[0] else 0
            handle_pen_sample(cursor_x, cursor_y, btn, now)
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
                                pen_btn_state = btn_pressed
                                continue

                            dx = val_x - last_val_x
                            dy = val_y - last_val_y
                            last_val_x = val_x
                            last_val_y = val_y

                            gain = 1.0 if btn_pressed == 1 else HOVER_GAIN
                            target_x = max(0.0, min(float(WIDTH - 1), target_x + dx * scale_x * gain))
                            target_y = max(float(HUD_HEIGHT), min(float(HEIGHT - 1), target_y - dy * scale_y * gain))

                            # Snap immediately on button transitions to prevent stroke-start drag tails
                            if btn_pressed != pen_btn_state:
                                cursor_x, cursor_y = target_x, target_y
                                pen_btn_state = btn_pressed
                                handle_pen_sample(cursor_x, cursor_y, pen_btn_state, now)
                except ValueError:
                    pass

            # Smoothly interpolate cursor between 50Hz serial packets at 200Hz frame rate
            chase_hz = SMOOTH_DRAW_HZ if pen_btn_state == 1 else SMOOTH_HOVER_HZ
            alpha = 1.0 - math.exp(-chase_hz * dt)
            cursor_x += (target_x - cursor_x) * alpha
            cursor_y += (target_y - cursor_y) * alpha
            handle_pen_sample(cursor_x, cursor_y, pen_btn_state, now)

        # 3. Check Multi-Stroke Commit Timeout
        if (not is_drawing) and active_strokes and (last_pen_up_time is not None):
            if (now - last_pen_up_time) >= commit_delay:
                commit_active_character(now)

        # 4. Render Frame
        screen.fill((12, 14, 18))
        mode = modes[mode_idx]
        charset_mode = charset_modes[charset_idx]

        if mode != "FREEHAND":
            grid_color = (28, 32, 40)
            for x in range(0, WIDTH + 1, CELL_SIZE):
                pygame.draw.line(screen, grid_color, (x, HUD_HEIGHT), (x, HEIGHT), 1)
            for y in range(HUD_HEIGHT, HEIGHT + 1, CELL_SIZE):
                pygame.draw.line(screen, grid_color, (0, y), (WIDTH, y), 1)

            if mode == "TYPEWRITER":
                tx = grid_col * CELL_SIZE
                ty = HUD_HEIGHT + grid_row * CELL_SIZE
                pygame.draw.rect(screen, (25, 45, 65), (tx + 1, ty + 1, CELL_SIZE - 2, CELL_SIZE - 2))
                pygame.draw.rect(screen, (80, 180, 255), (tx, ty, CELL_SIZE, CELL_SIZE), 2)

        draw_stroke_list(screen, freehand_strokes, (240, 240, 240), 3)

        # Render committed glyphs (strokes fly in, then morph into crisp font if available)
        for g in glyphs:
            if render_font_mode and g.pred_char is not None and g.is_settled(now):
                color = (245, 250, 255) if g.pred_conf >= 0.65 else (255, 215, 110)
                txt_surf = glyph_font.render(g.pred_char, True, color)
                cx, cy = cell_center_px(g.col, g.row)
                rect = txt_surf.get_rect(center=(int(cx), int(cy)))
                screen.blit(txt_surf, rect)
            else:
                draw_stroke_list(screen, g.get_display_strokes(now), (245, 248, 255), 3)

        # Render active strokes + asymmetric merge-zone border (turns green when ready for instant commit)
        if active_strokes:
            draw_stroke_list(screen, active_strokes, (80, 235, 255), 3)
            min_x, min_y, max_x, max_y = get_strokes_bbox(active_strokes)
            mz_x = int(min_x - MERGE_MARGIN_X)
            mz_y = int(min_y - MERGE_MARGIN_Y)
            mz_w = max(12, int((max_x - min_x) + 2 * MERGE_MARGIN_X))
            mz_h = max(12, int((max_y - min_y) + 2 * MERGE_MARGIN_Y))

            cursor_outside_mz = not (mz_x <= cursor_x <= mz_x + mz_w and mz_y <= cursor_y <= mz_y + mz_h)
            box_color = (90, 230, 140) if (not is_drawing and cursor_outside_mz) else (60, 150, 175)
            pygame.draw.rect(screen, box_color, (mz_x, mz_y, mz_w, mz_h), 1)

            if not is_drawing and last_pen_up_time is not None:
                frac = min(1.0, (now - last_pen_up_time) / commit_delay)
                pygame.draw.rect(screen, (80, 235, 255), (mz_x, mz_y + mz_h + 3, int(mz_w * frac), 3))

        # AI Inspector Panel (bottom-left): shows 28x28 CNN input + Top-3 predictions
        if glyphs and glyphs[-1].surf_28 is not None:
            last_g = glyphs[-1]
            panel_w, panel_h = 258, 104
            px0, py0 = 12, HEIGHT - panel_h - 12
            pygame.draw.rect(screen, (20, 24, 32), (px0, py0, panel_w, panel_h), border_radius=6)
            pygame.draw.rect(screen, (60, 75, 95), (px0, py0, panel_w, panel_h), 1, border_radius=6)

            preview = pygame.transform.scale(last_g.surf_28, (84, 84))
            screen.blit(preview, (px0 + 10, py0 + 10))
            pygame.draw.rect(screen, (80, 180, 255), (px0 + 10, py0 + 10, 84, 84), 1)

            title = small_font.render(f"CNN [{last_g.charset_mode}] 28x28", True, (150, 175, 200))
            screen.blit(title, (px0 + 104, py0 + 8))

            if last_g.top3:
                for i, (ch, conf) in enumerate(last_g.top3):
                    ry = py0 + 30 + i * 22
                    bar_color = (80, 235, 160) if i == 0 else (90, 130, 175)
                    lbl = hud_font.render(f"{ch} {conf*100:4.0f}%", True, (235, 240, 245))
                    screen.blit(lbl, (px0 + 104, ry))
                    bar_w = int(68 * conf)
                    pygame.draw.rect(screen, (40, 48, 60), (px0 + 178, ry + 5, 68, 8))
                    pygame.draw.rect(screen, bar_color, (px0 + 178, ry + 5, bar_w, 8))
            else:
                msg = small_font.render("No model for mode", True, (255, 190, 100))
                sub = small_font.render("(Raw stroke shown)", True, (140, 150, 165))
                screen.blit(msg, (px0 + 104, py0 + 38))
                screen.blit(sub, (px0 + 104, py0 + 58))

        # Top HUD bar
        pygame.draw.rect(screen, (22, 26, 34), (0, 0, WIDTH, HUD_HEIGHT))
        pygame.draw.line(screen, (55, 65, 80), (0, HUD_HEIGHT), (WIDTH, HUD_HEIGHT), 1)

        if recognizer.has_model_for(charset_mode):
            ai_tag = f"AI: {'FONT' if render_font_mode else 'STROKE'} [R]"
        else:
            ai_tag = f"AI: NO {charset_mode} MODEL"

        hud_left = (
            f"MODE: {mode} [M] | SET: {charset_mode} [L] | DIR: {direction} [D] | "
            f"{ai_tag} | SENS: {scale_x:.0f} | DLY: {commit_delay:.2f}s | N: {len(glyphs)}"
        )
        hud_right = "[[ / ]] Sens  [+/-] Delay  [TAB] Space  [ENTER] NewLine  [BKSP] Undo  [C] Center  [SPACE] Clear"
        screen.blit(hud_font.render(hud_left, True, (255, 225, 110)), (12, 7))
        screen.blit(small_font.render(hud_right, True, (150, 165, 185)), (12, 31))

        # Live pen cursor
        cursor_color = (0, 255, 120) if is_drawing else (255, 70, 70)
        pygame.draw.circle(screen, cursor_color, (int(cursor_x), int(cursor_y)), 5)

        pygame.display.flip()
        clock.tick(200)

    if ser is not None:
        ser.close()
    pygame.quit()


if __name__ == "__main__":
    main()