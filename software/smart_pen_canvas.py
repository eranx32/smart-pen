import argparse
import math
import sys
import time
import pygame
import serial

# ============================================================
# Default Configuration
# ============================================================
DEFAULT_PORT    = "COM11"
BAUD_RATE       = 115200

WIDTH, HEIGHT   = 1000, 800
HUD_HEIGHT      = 50
CELL_SIZE       = 50      # 50x50 px cells -> 20 columns x 15 rows
CELL_PADDING    = 7       # Inner margin inside each grid cell

SCALE_X         = 100.0
SCALE_Y         = 100.0

# Multi-stroke grouping parameters (for characters like Hebrew He, Qof, Alef)
CHAR_COMMIT_DELAY = 0.55  # Seconds after pen-up before locking character
MERGE_MARGIN_PX   = 40    # Proximity margin around active bbox to merge strokes
MIN_STROKE_LEN    = 2.0   # Ignore accidental micro-clicks
SNAP_ANIM_SEC     = 0.22  # Smooth glide duration into the target grid cell

GRID_COLS = WIDTH // CELL_SIZE
GRID_ROWS = (HEIGHT - HUD_HEIGHT) // CELL_SIZE


# ============================================================
# Geometry & Normalization Helpers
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

    # Prevent tiny glyphs (like Hebrew Yod or periods) from blowing up to full cell size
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


def find_free_spatial_cell(start_col, start_row, direction, occupied):
    """Return (start_col, start_row) if free, else nudge to nearest free cell."""
    col = max(0, min(GRID_COLS - 1, start_col))
    row = max(0, min(GRID_ROWS - 1, start_row))
    if (col, row) not in occupied:
        return col, row

    step = -1 if direction == "RTL" else 1

    # 1. Search ahead in writing direction on the same row
    c = col + step
    while 0 <= c < GRID_COLS:
        if (c, row) not in occupied:
            return c, row
        c += step

    # 2. Search opposite direction on the same row
    c = col - step
    while 0 <= c < GRID_COLS:
        if (c, row) not in occupied:
            return c, row
        c -= step

    # 3. Fallback: scan rows downward from the current row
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
# Animated Committed Glyph
# ============================================================
class GridGlyph:
    def __init__(self, raw_strokes, col, row, created_at):
        self.raw_strokes = raw_strokes
        self.target_strokes = normalize_strokes_to_cell(raw_strokes, col, row)
        self.col = col
        self.row = row
        self.created_at = created_at

    def get_display_strokes(self, now):
        elapsed = now - self.created_at
        if elapsed >= SNAP_ANIM_SEC:
            return self.target_strokes

        t = max(0.0, min(1.0, elapsed / SNAP_ANIM_SEC))
        ease = 1.0 - (1.0 - t) ** 3  # Smooth ease-out cubic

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
    parser = argparse.ArgumentParser(description="Smart Pen Auto-Aligned Grid Canvas")
    parser.add_argument("--port", default=DEFAULT_PORT, help="Serial COM port (default: COM11)")
    parser.add_argument("--baud", type=int, default=BAUD_RATE, help="Serial baud rate (default: 115200)")
    parser.add_argument("--sim", action="store_true", help="Run with mouse simulation instead of ESP32")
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
            print("Tip: Run with --sim to test the grid layout using your mouse.")
            sys.exit(1)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Smart Pen - Auto-Aligned Grid Canvas")
    hud_font = pygame.font.SysFont("consolas", 16)
    small_font = pygame.font.SysFont("consolas", 13)
    clock = pygame.time.Clock()

    modes = ["TYPEWRITER", "SPATIAL", "FREEHAND"]
    mode_idx = 0
    direction = "RTL"  # "RTL" for Hebrew, "LTR" for English / Numbers

    grid_col = GRID_COLS - 1 if direction == "RTL" else 0
    grid_row = 0

    glyphs = []
    occupied = {}
    freehand_strokes = []

    active_strokes = []
    is_drawing = False
    last_pen_up_time = None

    cursor_x, cursor_y = canvas_center_px()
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
        nonlocal grid_col, grid_row, cursor_x, cursor_y, is_drawing, last_pen_up_time
        glyphs = []
        occupied = {}
        freehand_strokes = []
        active_strokes = []
        is_drawing = False
        last_pen_up_time = None
        grid_col = GRID_COLS - 1 if direction == "RTL" else 0
        grid_row = 0
        cursor_x, cursor_y = canvas_center_px()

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

        mode = modes[mode_idx]
        if mode == "TYPEWRITER":
            target_col, target_row = grid_col, grid_row
            if (target_col, target_row) in occupied:
                target_col, target_row = find_free_spatial_cell(target_col, target_row, direction, occupied)

            glyph = GridGlyph(valid_strokes, target_col, target_row, now)
            glyphs.append(glyph)
            occupied[(target_col, target_row)] = glyph

            # Advance only the target cell; keep pen cursor where user writes
            grid_col, grid_row = target_col, target_row
            advance_grid_cursor(1)

        elif mode == "SPATIAL":
            min_x, min_y, max_x, max_y = get_strokes_bbox(valid_strokes)
            raw_cx = (min_x + max_x) * 0.5
            raw_cy = (min_y + max_y) * 0.5
            raw_col = int(raw_cx // CELL_SIZE)
            raw_row = int((raw_cy - HUD_HEIGHT) // CELL_SIZE)

            target_col, target_row = find_free_spatial_cell(raw_col, raw_row, direction, occupied)
            glyph = GridGlyph(valid_strokes, target_col, target_row, now)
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
                freehand_strokes[-1].append((px, py))
            else:
                is_drawing = False
            return

        if btn_pressed == 1:
            if not is_drawing:
                if active_strokes:
                    min_x, min_y, max_x, max_y = get_strokes_bbox(active_strokes)
                    inside_merge_zone = (
                        (min_x - MERGE_MARGIN_PX) <= px <= (max_x + MERGE_MARGIN_PX) and
                        (min_y - MERGE_MARGIN_PX) <= py <= (max_y + MERGE_MARGIN_PX)
                    )
                    if not inside_merge_zone:
                        commit_active_character(now)

                active_strokes.append([])
                is_drawing = True
                last_pen_up_time = None

            active_strokes[-1].append((px, py))
        else:
            if is_drawing:
                is_drawing = False
                last_pen_up_time = now

    print("Smart Grid Canvas Ready!")
    print("Keys: [M] Mode | [D] RTL/LTR | [TAB] Space | [ENTER] New Line | [BACKSPACE] Undo | [C] Center | [SPACE] Clear | [+/-] Delay")

    running = True
    while running:
        now = time.time()

        # 1. Handle Keyboard & Window Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    reset_board()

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

                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    commit_delay = min(1.50, round(commit_delay + 0.05, 2))
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    commit_delay = max(0.20, round(commit_delay - 0.05, 2))

        # 2. Read Input Samples
        if args.sim:
            mx, my = pygame.mouse.get_pos()
            my = max(HUD_HEIGHT, min(HEIGHT - 1, my))
            cursor_x, cursor_y = float(mx), float(my)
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
                                continue

                            dx = val_x - last_val_x
                            dy = val_y - last_val_y
                            last_val_x = val_x
                            last_val_y = val_y

                            cursor_x = max(0.0, min(float(WIDTH - 1), cursor_x + dx * SCALE_X))
                            cursor_y = max(float(HUD_HEIGHT), min(float(HEIGHT - 1), cursor_y - dy * SCALE_Y))

                            handle_pen_sample(cursor_x, cursor_y, btn_pressed, now)
                except ValueError:
                    pass

        # 3. Check Multi-Stroke Commit Timeout
        if (not is_drawing) and active_strokes and (last_pen_up_time is not None):
            if (now - last_pen_up_time) >= commit_delay:
                commit_active_character(now)

        # 4. Render Frame
        screen.fill((12, 14, 18))
        mode = modes[mode_idx]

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

        for g in glyphs:
            draw_stroke_list(screen, g.get_display_strokes(now), (245, 248, 255), 3)

        if active_strokes:
            draw_stroke_list(screen, active_strokes, (80, 235, 255), 3)
            min_x, min_y, max_x, max_y = get_strokes_bbox(active_strokes)
            bx = int(min_x - 6)
            by = int(min_y - 6)
            bw = max(12, int((max_x - min_x) + 12))
            bh = max(12, int((max_y - min_y) + 12))
            pygame.draw.rect(screen, (60, 150, 175), (bx, by, bw, bh), 1)

            if not is_drawing and last_pen_up_time is not None:
                frac = min(1.0, (now - last_pen_up_time) / commit_delay)
                pygame.draw.rect(screen, (80, 235, 255), (bx, by + bh + 3, int(bw * frac), 3))

        # Top HUD bar
        pygame.draw.rect(screen, (22, 26, 34), (0, 0, WIDTH, HUD_HEIGHT))
        pygame.draw.line(screen, (55, 65, 80), (0, HUD_HEIGHT), (WIDTH, HUD_HEIGHT), 1)

        hud_left = f"MODE: {mode} [M] | DIR: {direction} [D] | DELAY: {commit_delay:.2f}s [+/-] | CHARS: {len(glyphs)}"
        hud_right = "[TAB] Space  [ENTER] NewLine  [BKSP] Undo  [C] CenterPen  [SPACE] Clear"
        screen.blit(hud_font.render(hud_left, True, (255, 225, 110)), (12, 8))
        screen.blit(small_font.render(hud_right, True, (150, 165, 185)), (12, 30))

        cursor_color = (0, 255, 120) if is_drawing else (255, 70, 70)
        pygame.draw.circle(screen, cursor_color, (int(cursor_x), int(cursor_y)), 5)

        pygame.display.flip()
        clock.tick(200)

    if ser is not None:
        ser.close()
    pygame.quit()


if __name__ == "__main__":
    main()