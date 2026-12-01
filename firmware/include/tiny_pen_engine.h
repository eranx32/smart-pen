#ifndef TINY_PEN_ENGINE_H_
#define TINY_PEN_ENGINE_H_

#include <Arduino.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define TINY_PEN_MAX_CLASSES 64
#define TINY_PEN_SHIFT_BITS  24

enum PenCharsetMode {
    PEN_MODE_ENG = 0,
    PEN_MODE_NUM = 1,
    PEN_MODE_HEB = 2
};

struct TinyConvLayer {
    int in_c;
    int out_c;
    int pad;
    const int8_t* weights;   // Layout: [out_c][in_c][3][3]
    const int32_t* bias;     // Quantized int32 bias
    const int32_t* mult;     // Q24 requantization multiplier per output channel
};

struct TinyLinearLayer {
    int in_c;
    int out_c;
    const int8_t* weights;   // Layout: [out_c][in_c]
    const int32_t* bias;
    const float* logit_scale;
};

struct TinyPenModel {
    TinyConvLayer conv1;
    TinyConvLayer conv2;
    TinyConvLayer conv3;
    TinyConvLayer conv4;
    TinyLinearLayer fc;
    int num_classes;
    const char* const* classes;
    bool has_size_router;
    const char* size_token;
    const char* size_labels[3];
    float t_yod_vav_px;
    float t_vav_nun_px;
};

struct TinyPenPrediction {
    const char* label;
    int class_index;
    float confidence;
    uint32_t infer_ms;
};

// Shared static ping-pong activation arena: 12,544 + 3,136 = 15,680 bytes total RAM
static uint8_t tp_buf_a[16 * 28 * 28];
static uint8_t tp_buf_b[16 * 14 * 14];

static void tp_conv3x3_relu_q(
    const uint8_t* in, int in_h, int in_w,
    const TinyConvLayer& layer,
    uint8_t* out
) {
    const int in_c = layer.in_c;
    const int out_c = layer.out_c;
    const int pad = layer.pad;
    const int out_h = in_h + 2 * pad - 2;
    const int out_w = in_w + 2 * pad - 2;
    const int in_hw = in_h * in_w;
    const int out_hw = out_h * out_w;

    for (int oc = 0; oc < out_c; ++oc) {
        const int32_t bias_oc = layer.bias[oc];
        const int32_t mult_oc = layer.mult[oc];
        const int8_t* w_oc = layer.weights + oc * (in_c * 9);
        uint8_t* out_oc = out + oc * out_hw;

        for (int oy = 0; oy < out_h; ++oy) {
            const int iy_base = oy - pad;
            for (int ox = 0; ox < out_w; ++ox) {
                const int ix_base = ox - pad;
                int32_t acc = bias_oc;

                for (int ic = 0; ic < in_c; ++ic) {
                    const uint8_t* in_ic = in + ic * in_hw;
                    const int8_t* w_ic = w_oc + ic * 9;

                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = iy_base + ky;
                        if (iy < 0 || iy >= in_h) continue;
                        const uint8_t* in_row = in_ic + iy * in_w;
                        const int8_t* w_row = w_ic + ky * 3;

                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = ix_base + kx;
                            if (ix < 0 || ix >= in_w) continue;
                            acc += (int32_t)in_row[ix] * (int32_t)w_row[kx];
                        }
                    }
                }

                // Fused ReLU + Q24 requantization into uint8 [0..255]
                if (acc <= 0) {
                    out_oc[oy * out_w + ox] = 0;
                } else {
                    int64_t scaled = ((int64_t)acc * (int64_t)mult_oc + (1LL << (TINY_PEN_SHIFT_BITS - 1))) >> TINY_PEN_SHIFT_BITS;
                    out_oc[oy * out_w + ox] = (scaled > 255) ? 255 : (uint8_t)scaled;
                }
            }
        }
    }
}

static void tp_maxpool2x2_u8(const uint8_t* in, int c, int in_h, int in_w, uint8_t* out) {
    const int out_h = in_h / 2;
    const int out_w = in_w / 2;
    const int in_hw = in_h * in_w;
    const int out_hw = out_h * out_w;

    for (int ch = 0; ch < c; ++ch) {
        const uint8_t* src = in + ch * in_hw;
        uint8_t* dst = out + ch * out_hw;
        for (int oy = 0; oy < out_h; ++oy) {
            const uint8_t* r0 = src + (oy * 2) * in_w;
            const uint8_t* r1 = r0 + in_w;
            for (int ox = 0; ox < out_w; ++ox) {
                const int ix = ox * 2;
                uint8_t m0 = (r0[ix] > r0[ix + 1]) ? r0[ix] : r0[ix + 1];
                uint8_t m1 = (r1[ix] > r1[ix + 1]) ? r1[ix] : r1[ix + 1];
                dst[oy * out_w + ox] = (m0 > m1) ? m0 : m1;
            }
        }
    }
}

static bool tp_class_allowed(const char* label, PenCharsetMode mode) {
    if (mode == PEN_MODE_HEB) return true;
    unsigned char ch = (unsigned char)label[0];
    if (mode == PEN_MODE_ENG) return isalpha(ch) != 0;
    if (mode == PEN_MODE_NUM) return isdigit(ch) != 0;
    return true;
}

static TinyPenPrediction tiny_pen_predict(
    const TinyPenModel& model,
    const uint8_t img_28x28[28 * 28],
    PenCharsetMode mode,
    float raw_h_px
) {
    const uint32_t t0 = millis();

    // Block 1: 1x28x28 -> 16x28x28 -> MaxPool -> 16x14x14
    tp_conv3x3_relu_q(img_28x28, 28, 28, model.conv1, tp_buf_a);
    tp_maxpool2x2_u8(tp_buf_a, model.conv1.out_c, 28, 28, tp_buf_b);

    // Block 2: 16x14x14 -> 32x14x14 -> MaxPool -> 32x7x7
    tp_conv3x3_relu_q(tp_buf_b, 14, 14, model.conv2, tp_buf_a);
    tp_maxpool2x2_u8(tp_buf_a, model.conv2.out_c, 14, 14, tp_buf_b);

    // Block 3: 32x7x7 -> 48x7x7 -> MaxPool -> 48x3x3
    tp_conv3x3_relu_q(tp_buf_b, 7, 7, model.conv3, tp_buf_a);
    tp_maxpool2x2_u8(tp_buf_a, model.conv3.out_c, 7, 7, tp_buf_b);

    // Block 4: 48x3x3 -> 64x1x1 (valid 3x3 conv)
    tp_conv3x3_relu_q(tp_buf_b, 3, 3, model.conv4, tp_buf_a);

    // Final Linear layer + Logit Masking
    float logits[TINY_PEN_MAX_CLASSES];
    int best_idx = 0;
    float max_logit = -1e30f;

    for (int oc = 0; oc < model.num_classes; ++oc) {
        if (!tp_class_allowed(model.classes[oc], mode)) {
            logits[oc] = -1e30f;
            continue;
        }
        int32_t acc = model.fc.bias[oc];
        const int8_t* w_row = model.fc.weights + oc * model.fc.in_c;
        for (int ic = 0; ic < model.fc.in_c; ++ic) {
            acc += (int32_t)tp_buf_a[ic] * (int32_t)w_row[ic];
        }
        float val = (float)acc * model.fc.logit_scale[oc];
        logits[oc] = val;
        if (val > max_logit) {
            max_logit = val;
            best_idx = oc;
        }
    }

    // Softmax confidence over allowed classes
    float exp_sum = 0.0f;
    for (int oc = 0; oc < model.num_classes; ++oc) {
        if (logits[oc] > -1e20f) {
            exp_sum += expf(logits[oc] - max_logit);
        }
    }
    float conf = (exp_sum > 0.0f) ? (1.0f / exp_sum) : 0.0f;

    // Resolve Hebrew Yod / Vav / Nun Sofit by calibrated physical stroke height
    const char* final_label = model.classes[best_idx];
    if (mode == PEN_MODE_HEB && model.has_size_router && strcmp(final_label, model.size_token) == 0) {
        if (raw_h_px < model.t_yod_vav_px) {
            final_label = model.size_labels[0];
        } else if (raw_h_px < model.t_vav_nun_px) {
            final_label = model.size_labels[1];
        } else {
            final_label = model.size_labels[2];
        }
    }

    TinyPenPrediction pred;
    pred.label = final_label;
    pred.class_index = best_idx;
    pred.confidence = conf;
    pred.infer_ms = millis() - t0;
    return pred;
}

#endif // TINY_PEN_ENGINE_H_