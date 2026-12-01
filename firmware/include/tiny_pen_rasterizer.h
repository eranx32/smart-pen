#ifndef TINY_PEN_RASTERIZER_H_
#define TINY_PEN_RASTERIZER_H_

#include <math.h>
#include <stdint.h>
#include <string.h>

#define TP_MAX_STROKE_PTS   256
#define TP_BASE_SCALE_PX    100.0f   // Matches BASE_SCALE in smart_pen_canvas.py
#define TP_MERGE_MARGIN_X   0.25f    // 25px / 100.0 -> matches MERGE_MARGIN_X
#define TP_MERGE_MARGIN_Y   0.28f    // 28px / 100.0 -> matches MERGE_MARGIN_Y
#define TP_COMMIT_DELAY_MS  550      // Multi-stroke grace timer (ms)
#define TP_MIN_PT_STEP      0.008f   // ~0.8px minimum distance between saved points

struct StrokePoint {
    float x;
    float y;
    uint8_t new_stroke;
};

class OnChipStrokeCapture {
public:
    void reset() {
        count_ = 0;
        is_drawing_ = false;
        has_pending_ = false;
        last_pen_up_ms_ = 0;
    }

    /**
     * Feed live 3D-fused (pos_x, pos_y, btn) at 50Hz.
     * Returns true whenever a full character is ready in out_img[28*28] and out_raw_h_px.
     */
    bool update(float pos_x, float pos_y, int btn, uint32_t now_ms,
                uint8_t out_img[28 * 28], float& out_raw_h_px) {
        bool ready = false;

        if (btn == 1) {
            if (!is_drawing_) {
                // Starting a new stroke: check if it falls outside the previous character's merge zone
                if (has_pending_ && count_ > 0) {
                    if (!isInsideMergeZone(pos_x, pos_y)) {
                        ready = finalizeCharacter(out_img, out_raw_h_px);
                    }
                }
                is_drawing_ = true;
                has_pending_ = true;
                appendPoint(pos_x, pos_y, 1);
            } else {
                if (count_ == 0 ||
                    hypotf(pos_x - pts_[count_ - 1].x, pos_y - pts_[count_ - 1].y) >= TP_MIN_PT_STEP) {
                    appendPoint(pos_x, pos_y, 0);
                }
            }
        } else {
            if (is_drawing_) {
                is_drawing_ = false;
                last_pen_up_ms_ = now_ms;
            }
            if (has_pending_ && count_ > 0 && (now_ms - last_pen_up_ms_) >= TP_COMMIT_DELAY_MS) {
                ready = finalizeCharacter(out_img, out_raw_h_px);
            }
        }
        return ready;
    }

private:
    StrokePoint pts_[TP_MAX_STROKE_PTS];
    uint8_t hi_buf_[56 * 56];  // 3.1 KB 2x supersampling buffer
    int count_ = 0;
    bool is_drawing_ = false;
    bool has_pending_ = false;
    uint32_t last_pen_up_ms_ = 0;

    void appendPoint(float x, float y, uint8_t new_stroke) {
        if (count_ < TP_MAX_STROKE_PTS) {
            pts_[count_].x = x;
            pts_[count_].y = y;
            pts_[count_].new_stroke = new_stroke;
            count_++;
        }
    }

    void computeBBox(float& min_x, float& min_y, float& max_x, float& max_y) const {
        min_x = max_x = pts_[0].x;
        min_y = max_y = pts_[0].y;
        for (int i = 1; i < count_; ++i) {
            if (pts_[i].x < min_x) min_x = pts_[i].x;
            if (pts_[i].x > max_x) max_x = pts_[i].x;
            if (pts_[i].y < min_y) min_y = pts_[i].y;
            if (pts_[i].y > max_y) max_y = pts_[i].y;
        }
    }

    bool isInsideMergeZone(float x, float y) const {
        float min_x, min_y, max_x, max_y;
        computeBBox(min_x, min_y, max_x, max_y);
        return (x >= (min_x - TP_MERGE_MARGIN_X) && x <= (max_x + TP_MERGE_MARGIN_X) &&
                y >= (min_y - TP_MERGE_MARGIN_Y) && y <= (max_y + TP_MERGE_MARGIN_Y));
    }

    void drawDisk56(float cx, float cy, float r) {
        int x0 = (int)floorf(cx - r);
        int x1 = (int)ceilf(cx + r);
        int y0 = (int)floorf(cy - r);
        int y1 = (int)ceilf(cy + r);
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > 55) x1 = 55;
        if (y1 > 55) y1 = 55;
        const float r2 = r * r;

        for (int y = y0; y <= y1; ++y) {
            float dy = (float)y - cy;
            for (int x = x0; x <= x1; ++x) {
                float dx = (float)x - cx;
                if (dx * dx + dy * dy <= r2) {
                    hi_buf_[y * 56 + x] = 255;
                }
            }
        }
    }

    void drawSegment56(float x0, float y0, float x1, float y1, float r) {
        float dist = hypotf(x1 - x0, y1 - y0);
        int steps = (int)ceilf(dist * 1.5f);
        if (steps < 1) steps = 1;
        for (int s = 0; s <= steps; ++s) {
            float t = (float)s / (float)steps;
            drawDisk56(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r);
        }
    }

    bool finalizeCharacter(uint8_t out_img[28 * 28], float& out_raw_h_px) {
        if (count_ == 0) {
            has_pending_ = false;
            return false;
        }

        // Ignore tiny bounce clicks (total path less than ~6px)
        float total_len = 0.0f;
        for (int i = 1; i < count_; ++i) {
            if (!pts_[i].new_stroke) {
                total_len += hypotf(pts_[i].x - pts_[i - 1].x, pts_[i].y - pts_[i - 1].y);
            }
        }
        if (total_len * TP_BASE_SCALE_PX < 6.0f) {
            count_ = 0;
            has_pending_ = false;
            return false;
        }

        float min_x, min_y, max_x, max_y;
        computeBBox(min_x, min_y, max_x, max_y);
        float w = max_x - min_x;
        float h = max_y - min_y;
        out_raw_h_px = h * TP_BASE_SCALE_PX;

        float raw_cx = (min_x + max_x) * 0.5f;
        float raw_cy = (min_y + max_y) * 0.5f;
        float max_dim = (w > h) ? w : h;
        if (max_dim < 0.01f) max_dim = 0.01f;

        // Match Python's inner=76 in 112x112 -> inner=38 in 56x56, stroke radius=2.5px
        const float scale = 38.0f / max_dim;
        const float center = 28.0f;
        const float radius = 2.5f;

        memset(hi_buf_, 0, sizeof(hi_buf_));

        for (int i = 0; i < count_; ++i) {
            // Flip Y so desk-up (+PosY) maps to image-top (row 0)
            float px = center + (pts_[i].x - raw_cx) * scale;
            float py = center - (pts_[i].y - raw_cy) * scale;

            if (i > 0 && !pts_[i].new_stroke) {
                float prev_x = center + (pts_[i - 1].x - raw_cx) * scale;
                float prev_y = center - (pts_[i - 1].y - raw_cy) * scale;
                drawSegment56(prev_x, prev_y, px, py, radius);
            } else {
                drawDisk56(px, py, radius);
            }
        }

        // 2x2 box downsample (56x56 -> 28x28) + peak intensity normalization
        uint8_t peak = 0;
        for (int y = 0; y < 28; ++y) {
            const uint8_t* r0 = hi_buf_ + (y * 2) * 56;
            const uint8_t* r1 = r0 + 56;
            for (int x = 0; x < 28; ++x) {
                int ix = x * 2;
                uint16_t avg = ((uint16_t)r0[ix] + r0[ix + 1] + r1[ix] + r1[ix + 1]) >> 2;
                out_img[y * 28 + x] = (uint8_t)avg;
                if (avg > peak) peak = (uint8_t)avg;
            }
        }
        if (peak > 12) {
            for (int i = 0; i < 28 * 28; ++i) {
                out_img[i] = (uint8_t)(((uint16_t)out_img[i] * 255) / peak);
            }
        }

        count_ = 0;
        has_pending_ = false;
        return true;
    }
};

#endif // TINY_PEN_RASTERIZER_H_