// SPDX-License-Identifier: Apache-2.0
#include "attention_cpu.h"
#include "cpu_features.h"

#if defined(__aarch64__) && defined(__linux__)
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace ae {
namespace {
constexpr int queries = 4;
constexpr int columns = 16;
constexpr float probability_scale = 65535.f;

int padded(int size) {
    return (size + columns - 1) / columns * columns;
}

float quantize(const float *input, int8_t *output, int dim, int aligned_dim) {
    float32x4_t largest = vdupq_n_f32(0);
    for (int d = 0; d < dim; d += 4)
        largest = vmaxq_f32(largest, vabsq_f32(vld1q_f32(input + d)));
    const float max = vmaxvq_f32(largest);
    const float scale = max > 0.f ? max / 127.f : 1.f;
    const auto reciprocal = vdupq_n_f32(1.f / scale);
    int d = 0;
    for (; d + 16 <= dim; d += 16) {
        const auto quant = [&](int offset) { return vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input + d + offset), reciprocal)); };
        const auto lo = vcombine_s16(vqmovn_s32(quant(0)), vqmovn_s32(quant(4)));
        const auto hi = vcombine_s16(vqmovn_s32(quant(8)), vqmovn_s32(quant(12)));
        vst1q_s8(output + d, vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
    }
    for (; d < dim; ++d) output[d] = static_cast<int8_t>(std::clamp(std::lround(input[d] / scale), -127l, 127l));
    std::fill(output + d, output + aligned_dim, 0);
    return scale;
}

// Each key group has four lanes. A lane contains four dimensions of one key.
__attribute__((target("arch=armv8.2-a+dotprod")))
void dot_scores(const int8_t *query, const int8_t *key, const float *key_scale,
                float *scores, int depth, int keys, const float *query_scale) {
    for (int row = 0; row < keys; row += 4) {
        const auto *packed = key + row * depth;
        int32x4_t sums[queries]{};
        for (int d = 0; d < depth; d += 16) {
            const auto *block = packed + d * 4;
            const int8x16_t a = vld1q_s8(block), b = vld1q_s8(block + 16);
            const int8x16_t c = vld1q_s8(block + 32), f = vld1q_s8(block + 48);
            for (int q = 0; q < queries; ++q) {
                const auto input = vld1q_s8(query + q * depth + d);
                auto sum = vdotq_laneq_s32(sums[q], a, input, 0);
                sum = vdotq_laneq_s32(sum, b, input, 1);
                sum = vdotq_laneq_s32(sum, c, input, 2);
                sums[q] = vdotq_laneq_s32(sum, f, input, 3);
            }
        }
        const auto scale = vld1q_f32(key_scale + row);
        for (int q = 0; q < queries; ++q) {
            const auto f = vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(sums[q]), scale), query_scale[q]);
            vst1q_f32(scores + q * keys + row, f);
        }
    }
}

void pack_values(const float *source, uint8_t *packed, float *scales, int tokens, int dim) {
    for (int d = 0; d < dim; d += 4) {
        const float *tile = source + (d / columns) * columns * tokens + d % columns;
        float32x4_t max = vdupq_n_f32(0);
        for (int i = 0; i < tokens; ++i)
            max = vmaxq_f32(max, vabsq_f32(vld1q_f32(tile + i * columns)));
        auto scale = vmulq_n_f32(max, 1.f / 127.f);
        scale = vbslq_f32(vcgtzq_f32(scale), scale, vdupq_n_f32(1.f));
        vst1q_f32(scales + d, scale);
        const auto inv = vdivq_f32(vdupq_n_f32(1.f), scale);
        auto *group = packed + d * tokens;
        for (int i = 0; i < tokens; i += 4) {
            const auto quant = [&](int row) { return vcvtnq_s32_f32(vmulq_f32(vld1q_f32(tile + (i + row) * columns), inv)); };
            const auto low = vcombine_s16(vmovn_s32(quant(0)), vmovn_s32(quant(1)));
            const auto high = vcombine_s16(vmovn_s32(quant(2)), vmovn_s32(quant(3)));
            const auto bytes = vcombine_s8(vmovn_s16(low), vmovn_s16(high));
            // Transpose 4 token rows into 4 value lanes, then shift int8 to uint8.
            static const uint8_t transpose[] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
            auto transposed = vqtbl1q_u8(vreinterpretq_u8_s8(bytes), vld1q_u8(transpose));
            vst1q_u8(group + i * 4, veorq_u8(transposed, vdupq_n_u8(128)));
        }
    }
}

float32x4_t scaled_exp(float32x4_t input) {
    // Scores below -16 round to zero even before normalization in Q16.
    const auto x = vmaxq_f32(input, vdupq_n_f32(-16.f));
    const auto exponent = vcvtnq_s32_f32(vmulq_n_f32(x, 1.4426950408889634f));
    const auto residual = vfmsq_n_f32(x, vcvtq_f32_s32(exponent), 0.6931471805599453f);
    // Range-reduced Taylor polynomial on [-log(2)/2, log(2)/2].
    auto p = vfmaq_n_f32(vdupq_n_f32(1.f / 24.f), residual, 1.f / 120.f);
    p = vfmaq_f32(vdupq_n_f32(1.f / 6.f), residual, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), residual, p);
    p = vfmaq_f32(vdupq_n_f32(1.f), residual, p);
    p = vfmaq_f32(vdupq_n_f32(1.f), residual, p);
    const auto biased_exponent = vaddq_s32(exponent, vdupq_n_s32(127));
    const auto power_of_two = vreinterpretq_f32_s32(vshlq_n_s32(biased_exponent, 23));
    return vmulq_f32(p, vmulq_n_f32(power_of_two, probability_scale));
}

uint32_t quantize_probabilities(float *row, uint8_t *low, uint8_t *high, int tokens, int valid) {
    const float missing = -std::numeric_limits<float>::infinity();
    std::fill(row + valid, row + tokens, missing);
    auto maximum = vdupq_n_f32(missing);
    for (int i = 0; i < tokens; i += 4)
        maximum = vmaxq_f32(maximum, vld1q_f32(row + i));
    maximum = vdupq_n_f32(vmaxvq_f32(maximum));
    uint32x4_t sum = vdupq_n_u32(0);
    for (int i = 0; i < tokens; i += 16) {
        uint32x4_t q[4];
        for (int k = 0; k < 4; ++k) {
            q[k] = vcvtnq_u32_f32(scaled_exp(vsubq_f32(vld1q_f32(row + i + 4 * k), maximum)));
            sum = vaddq_u32(sum, q[k]);
        }
        const auto a = vcombine_u16(vmovn_u32(q[0]), vmovn_u32(q[1]));
        const auto b = vcombine_u16(vmovn_u32(q[2]), vmovn_u32(q[3]));
        vst1q_u8(low + i, vcombine_u8(vmovn_u16(a), vmovn_u16(b)));
        vst1q_u8(high + i, vcombine_u8(vshrn_n_u16(a, 8), vshrn_n_u16(b, 8)));
    }
    return vaddvq_u32(sum);
}

__attribute__((target("arch=armv8.2-a+dotprod")))
void dot_values(const uint8_t *value, const float *scale, const uint8_t *low, const uint8_t *high,
                const uint32_t *sum, float *out, int tokens, int dim, int count, int stride) {
    for (int d = 0; d < dim; d += 4) {
        const auto *packed = value + d * tokens;
        uint32x4_t lower_acc[queries]{}, upper_acc[queries]{};
        for (int i = 0; i < tokens; i += 16) {
            const auto *block = packed + i * 4;
            const uint8x16_t a = vld1q_u8(block), b = vld1q_u8(block + 16);
            const uint8x16_t c = vld1q_u8(block + 32), f = vld1q_u8(block + 48);
            for (int q = 0; q < queries; ++q) {
                const auto l = vld1q_u8(low + q * tokens + i);
                auto z = vdotq_laneq_u32(lower_acc[q], a, l, 0);
                z = vdotq_laneq_u32(z, b, l, 1);
                z = vdotq_laneq_u32(z, c, l, 2);
                lower_acc[q] = vdotq_laneq_u32(z, f, l, 3);
                const auto h = vld1q_u8(high + q * tokens + i);
                auto u = vdotq_laneq_u32(upper_acc[q], a, h, 0);
                u = vdotq_laneq_u32(u, b, h, 1);
                u = vdotq_laneq_u32(u, c, h, 2);
                upper_acc[q] = vdotq_laneq_u32(u, f, h, 3);
            }
        }
        const auto vscale = vld1q_f32(scale + d);
        for (int q = 0; q < count; ++q) {
            const auto x = vfmaq_n_f32(vcvtq_f32_u32(lower_acc[q]),
                                       vcvtq_f32_u32(upper_acc[q]), 256.f);
            const float denominator = static_cast<float>(sum[q]);
            const auto corrected = vsubq_f32(x, vdupq_n_f32(128.f * denominator));
            vst1q_f32(out + q * stride + d, vmulq_f32(vscale, vmulq_n_f32(corrected, 1.f / denominator)));
        }
    }
}
}

ArmAttention::ArmAttention(int dim, int tokens, int workers) {
    if ((dim != 56 && dim != 64) || tokens < 32 || !runtime_dotprod()) return;
    scratch.resize(workers);
    const size_t rows = padded(tokens);
    for (auto &slot : scratch) {
        slot.value.resize(rows * padded(dim));
        slot.scores.resize(queries * rows);
        slot.key_scales.resize(rows);
        slot.packed_key.resize(rows * padded(dim));
        slot.packed_value.resize(rows * dim);
        slot.probability_low.resize(queries * rows);
        slot.probability_high.resize(queries * rows);
    }
}

ggml_tensor *ArmAttention::append(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v) {
    if (scratch.empty() || q->ne[1] != k->ne[1]) return nullptr;
    ggml_tensor *inputs[]{q, k, v};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, q->ne[0], q->ne[2], q->ne[1], 1, inputs, 3,
                          compute, static_cast<int>(scratch.size()), this);
}

void ArmAttention::compute(ggml_tensor *dst, int thread, int threads, void *userdata) {
    auto &scratch = static_cast<ArmAttention *>(userdata)->scratch[thread];
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
    const int dim = static_cast<int>(q->ne[0]), n = static_cast<int>(q->ne[1]);
    const int heads = static_cast<int>(q->ne[2]);
    const int tokens = padded(n), padded_dim = padded(dim);
    const float factor = 1.f / std::sqrt(static_cast<float>(dim));
    auto *out = static_cast<float *>(dst->data);
    const auto row = [](const ggml_tensor &tensor, int head, int token) {
        return static_cast<const char *>(tensor.data) + head * tensor.nb[2] + token * tensor.nb[1];
    };

    for (int head = thread; head < heads; head += threads) {
        std::fill(scratch.value.begin(), scratch.value.end(), 0.f);
        std::fill(scratch.packed_key.begin(), scratch.packed_key.end(), 0);
        std::fill(scratch.key_scales.begin(), scratch.key_scales.end(), 0.f);
        alignas(16) float decoded[64];
        alignas(16) int8_t key_row[64];

        // Pack each head's keys and values once for all query tiles.
        for (int i = 0; i < n; ++i) {
            const auto float_row = [&](const ggml_tensor &tensor) {
                const auto *src = row(tensor, head, i);
                if (tensor.type == GGML_TYPE_F32) return reinterpret_cast<const float *>(src);
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), decoded, dim);
                return static_cast<const float *>(decoded);
            };
            scratch.key_scales[i] = quantize(float_row(*k), key_row, dim, padded_dim);
            auto *group = scratch.packed_key.data() + (i / 4) * 4 * padded_dim;
            for (int d = 0; d < padded_dim; d += 4)
                std::copy_n(key_row + d, 4, group + d * 4 + (i % 4) * 4);

            const auto *value = float_row(*v);
            for (int d = 0; d < dim; d += columns)
                std::copy_n(value + d, std::min(columns, dim - d),
                            scratch.value.data() + d * tokens + i * columns);
        }

        float value_scales[64];
        pack_values(scratch.value.data(), scratch.packed_value.data(), value_scales, tokens, dim);
        alignas(16) int8_t quantized_query[queries * 64];
        for (int first = 0; first < n; first += queries) {
            const int count = std::min(n - first, queries);
            float query_scales[queries]{};
            for (int r = 0; r < count; ++r)
                query_scales[r] = quantize(reinterpret_cast<const float *>(row(*q, head, first + r)),
                                            quantized_query + r * padded_dim, dim, padded_dim) * factor;
            std::fill(quantized_query + count * padded_dim, quantized_query + queries * padded_dim, 0);
            dot_scores(quantized_query, scratch.packed_key.data(), scratch.key_scales.data(),
                       scratch.scores.data(), padded_dim, tokens, query_scales);

            // Convert exp(score - max) to two byte planes. The value kernel
            // normalizes by the integer sum, preserving smaller contributions
            // that would round to zero with an 8-bit softmax.
            uint32_t sums[queries]{};
            for (int r = 0; r < count; ++r) {
                auto *scores = scratch.scores.data() + r * tokens;
                sums[r] = quantize_probabilities(scores, scratch.probability_low.data() + r * tokens,
                                                scratch.probability_high.data() + r * tokens, tokens, n);
            }
            for (int r = count; r < queries; ++r) {
                std::fill_n(scratch.probability_low.data() + r * tokens, tokens, 0);
                std::fill_n(scratch.probability_high.data() + r * tokens, tokens, 0);
            }
            dot_values(scratch.packed_value.data(), value_scales, scratch.probability_low.data(),
                       scratch.probability_high.data(), sums, out + (first * heads + head) * dim,
                       tokens, dim, count, heads * dim);
        }
    }
}
}
#else
namespace ae {
ArmAttention::ArmAttention(int, int, int) {}
ggml_tensor *ArmAttention::append(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
    return nullptr;
}
}
#endif
