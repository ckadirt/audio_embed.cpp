// SPDX-License-Identifier: Apache-2.0
// CLAP2 model and frontend adapted from clap.cpp, Copyright 2026 clap.cpp Authors.
#include "clap2.h"
#include "audio_embed.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ae {
namespace {
ggml_tensor *rms(Graph &graph, ggml_tensor *x, ggml_tensor *weight, float epsilon) {
    return ggml_mul(graph.ctx(), ggml_rms_norm(graph.ctx(), x, epsilon), graph.weight(weight));
}

struct Rotary {
    ggml_tensor *cosine;
    ggml_tensor *sine;
};

Rotary axial_rope(Graph &graph, int tokens, int heads, int width, int time, float theta) {
    const int pairs = width / heads / 2;
    std::vector<float> cosine(static_cast<size_t>(tokens) * pairs), sine(cosine.size());
    for (int token = 0; token < tokens; ++token) {
        const int patch_index = std::max(0, token - 1);
        for (int pair = 0; pair < pairs; ++pair) {
            const int position = pair < pairs / 2 ? patch_index / time : patch_index % time;
            const int band = pair % (pairs / 2);
            const float angle = token == 0 ? 0.f : float(position) * std::pow(theta, -float(band) / (pairs / 2));
            cosine[static_cast<size_t>(token) * pairs + pair] = std::cos(angle);
            sine[static_cast<size_t>(token) * pairs + pair] = std::sin(angle);
        }
    }
    return {graph.input(cosine, pairs, tokens), graph.input(sine, pairs, tokens)};
}

void rotate_rows(ggml_tensor *output, const ggml_tensor *input, const ggml_tensor *cosine,
                 const ggml_tensor *sine, int thread, int threads, void *) {
    const int64_t pairs = cosine->ne[0], tokens = cosine->ne[1];
    const int64_t head_width = 2 * pairs, heads = input->ne[0] / head_width;
    const auto *src = static_cast<const float *>(input->data);
    const auto *cos = static_cast<const float *>(cosine->data);
    const auto *sin = static_cast<const float *>(sine->data);
    auto *dst = static_cast<float *>(output->data);
    // Q/K are strided views of QKV. The result owns contiguous rows so
    // attention can consume them without separate slice copies.
    const int64_t total = tokens * heads;
    const int64_t first = total * thread / threads, last = total * (thread + 1) / threads;
    for (int64_t row = first; row < last; ++row) {
        const int64_t token = row / heads;
        const int64_t source_offset = token * (input->nb[1] / sizeof(float)) + (row % heads) * head_width;
        const int64_t offset = row * head_width, table_offset = token * pairs;
        for (int64_t pair = 0; pair < pairs; ++pair) {
            const float u = src[source_offset + 2 * pair], v = src[source_offset + 2 * pair + 1];
            const float c = cos[table_offset + pair], s = sin[table_offset + pair];
            dst[offset + 2 * pair] = u * c - v * s;
            dst[offset + 2 * pair + 1] = u * s + v * c;
        }
    }
}

ggml_tensor *rotate(Graph &g, ggml_tensor *qkv, int first, int width, int heads,
                    const Rotary &tables, bool fused) {
    auto *c = g.ctx();
    const int tokens = qkv->ne[1], pairs = width / heads / 2;
    auto *x = ggml_view_2d(c, qkv, width, tokens, qkv->nb[1], first * qkv->nb[0]);
    if (fused) {
        return ggml_map_custom3(c, x, tables.cosine, tables.sine, rotate_rows, GGML_N_TASKS_MAX, nullptr);
    }
    x = ggml_cont(c, x);
    auto *cos = ggml_reshape_4d(c, tables.cosine, 1, pairs, 1, tokens);
    auto *sin = ggml_reshape_4d(c, tables.sine, 1, pairs, 1, tokens);
    x = ggml_reshape_4d(c, x, 2, pairs, heads, tokens);
    auto *even = ggml_view_4d(c, x, 1, pairs, heads, tokens, x->nb[1], x->nb[2], x->nb[3], 0);
    auto *odd = ggml_view_4d(c, x, 1, pairs, heads, tokens, x->nb[1], x->nb[2], x->nb[3], sizeof(float));
    auto *a = ggml_sub(c, ggml_mul(c, even, cos), ggml_mul(c, odd, sin));
    auto *b = ggml_add(c, ggml_mul(c, even, sin), ggml_mul(c, odd, cos));
    return ggml_reshape_2d(c, ggml_concat(c, a, b, 0), width, tokens);
}

void scaled_residual(ggml_tensor *out, const ggml_tensor *before, const ggml_tensor *branch,
                     const ggml_tensor *scale, int thread, int threads, void *) {
    const int64_t cols = before->ne[0];
    const auto *x = static_cast<const float *>(before->data);
    const auto *y = static_cast<const float *>(branch->data);
    const auto *s = static_cast<const float *>(scale->data);
    auto *dst = static_cast<float *>(out->data);
    for (int64_t row = thread; row < before->ne[1]; row += threads) {
        const int64_t start = row * cols;
        for (int64_t d = 0; d < cols; ++d) {
            const float weighted = y[start + d] * s[d];
            dst[start + d] = x[start + d] + weighted;
        }
    }
}

ggml_tensor *residual(Graph &g, ggml_tensor *x, ggml_tensor *y, ggml_tensor *scale, bool fused) {
    if (fused) return ggml_map_custom3(g.ctx(), x, y, g.weight(scale), scaled_residual, GGML_N_TASKS_MAX, nullptr);
    return ggml_add(g.ctx(), x, ggml_mul(g.ctx(), y, g.weight(scale)));
}

ggml_tensor *attention(Graph &g, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v, int heads, bool flash,
                       ArmAttention *arm = nullptr, bool direct = false) {
    auto *c = g.ctx();
    const int width = q->ne[0], dim = width / heads, nq = q->ne[1], nk = k->ne[1];
    q = ggml_permute(c, ggml_reshape_3d(c, q, dim, heads, nq), 0, 2, 1, 3);
    k = ggml_permute(c, ggml_reshape_3d(c, k, dim, heads, nk), 0, 2, 1, 3);
    v = ggml_view_3d(c, v, dim, heads, nk, dim * v->nb[0], v->nb[1], 0);
    if (arm && direct) {
        if (auto *out = arm->append(c, q, k, ggml_permute(c, v, 0, 2, 1, 3)))
            return ggml_reshape_2d(c, out, width, nq);
    }
    const float scale = 1.f / std::sqrt(float(dim));
    if (flash) {
        k = ggml_cast(c, k, GGML_TYPE_F16);
        v = ggml_cast(c, ggml_permute(c, v, 0, 2, 1, 3), GGML_TYPE_F16);
        if (arm) {
            if (auto *out = arm->append(c, q, k, v))
                return ggml_reshape_2d(c, out, width, nq);
        }
        auto *out = ggml_flash_attn_ext(c, q, k, v, nullptr, scale, 0, 0);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        return ggml_reshape_2d(c, out, width, nq);
    }
    v = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));
    auto *scores = ggml_scale(c, g.matmul(k, q), scale);
    auto *out = g.matmul(v, ggml_soft_max(c, scores));
    return ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)), width, nq);
}
}

Clap2::Clap2(const char *path, WeightPacking packing)
    : checkpoint(path), revision(checkpoint.metadata("clap2.source_revision", false)) {
    const auto config = nlohmann::json::parse(checkpoint.metadata("clap2.config"));
    const auto processor = nlohmann::json::parse(checkpoint.metadata("clap2.processor_config"));
    const auto &audio = config.at("audio_config");
    const auto &rope = audio.at("rope_parameters");
    const auto &features = processor.at("feature_extractor");

    // The five published NaFlex audio towers share a frontend and differ in
    // tensor geometry. Large projects 1024 audio features into 960 dimensions.
    constexpr std::array variants{
        Shape{224, 224, 4, 640, 12}, Shape{320, 320, 5, 896, 12},
        Shape{512, 512, 8, 1408, 12}, Shape{640, 640, 10, 1728, 12},
        Shape{960, 1024, 16, 2816, 12},
    };
    const auto variant = std::find_if(variants.begin(), variants.end(), [&](const Shape &v) {
        return config.at("projection_dim") == v.projection &&
               audio.at("hidden_size") == v.width && audio.at("num_attention_heads") == v.heads &&
               audio.at("intermediate_size") == v.intermediate && audio.at("num_hidden_layers") == v.depth;
    });
    if (variant == variants.end() || config.at("projection_hidden_act") != "gelu" ||
        audio.at("num_mel_bins") != bins || audio.at("patch_size") != patch ||
        audio.at("num_register_tokens") != 1 || audio.at("hidden_act") != "silu" ||
        audio.at("attention_bias") != true || audio.at("mlp_bias") != true ||
        audio.at("use_qk_norm") != false || audio.at("pooler_hidden_act") != "gelu" ||
        rope.at("rope_type") != "axial" || features.at("sampling_rate") != sample_rate ||
        features.at("n_fft") != nfft || features.at("hop_length") != hop ||
        features.at("feature_size") != bins || features.at("patch_size") != patch ||
        !features.at("max_num_patches").is_null())
        throw std::runtime_error("unsupported CLAP2 audio architecture or frontend");
    shape = *variant;
    const auto [projection, width, heads, intermediate, depth] = shape;

    epsilon = audio.at("rms_norm_eps");
    theta = rope.at("rope_theta");
    const float fmin = features.at("f_min"), fmax = features.at("f_max");
    if (!std::isfinite(epsilon) || epsilon <= 0 || !std::isfinite(theta) || theta <= 0 ||
        !std::isfinite(fmin) || !std::isfinite(fmax) || fmin < 0 || fmin >= fmax || fmax > sample_rate / 2)
        throw std::runtime_error("invalid CLAP2 frontend parameters");
    build_frontend(fmin, fmax);

    const auto linear = [this](const std::string &name, int in, int out, bool bias = true) -> Linear {
        return {checkpoint.tensor(name + ".weight", {in, out}),
                bias ? checkpoint.tensor(name + ".bias", {out}) : nullptr};
    };
    const bool packed_q8 = packing != WeightPacking::mapped;
    const bool pack_projections = packing == WeightPacking::projections_q8;
    if (packed_q8) checkpoint.initialize_q8(static_cast<size_t>(depth) * 4 + (pack_projections ? 2 : 0));
    const auto transformer_linear = [&](const std::string &name, int in, int out) {
        auto weights = linear(name, in, out);
        if (packed_q8) weights.weight = checkpoint.pack_q8(weights.weight);
        return weights;
    };
    const std::string base = "audio_model.";
    patch_embedding = linear(base + "embeddings.patch_embedding", patch * patch, width, false);
    if (pack_projections) patch_embedding.weight = checkpoint.pack_q8(patch_embedding.weight);
    register_token = checkpoint.tensor(base + "embeddings.register_tokens", {width, 1, 1});
    patch_norm = checkpoint.tensor(base + "embeddings.layernorm.weight", {width});
    norm = checkpoint.tensor(base + "norm.weight", {width});
    for (int index = 0; index < depth; ++index) {
        const auto name = base + "encoder.layers." + std::to_string(index);
        layers.push_back({
            checkpoint.tensor(name + ".input_layernorm.weight", {width}),
            checkpoint.tensor(name + ".post_attention_layernorm.weight", {width}),
            checkpoint.tensor(name + ".layer_scale1.lambda1", {width}),
            checkpoint.tensor(name + ".layer_scale2.lambda1", {width}),
            transformer_linear(name + ".self_attn.qkv_proj", width, 3 * width),
            transformer_linear(name + ".self_attn.o_proj", width, width),
            transformer_linear(name + ".mlp.gate_up_proj", width, 2 * intermediate),
            transformer_linear(name + ".mlp.down_proj", intermediate, width),
        });
    }

    probe = checkpoint.tensor(base + "head.probe", {width, 1, 1});
    pool_norm = checkpoint.tensor(base + "head.layernorm.weight", {width});
    pool_query = linear(base + "head.q_proj", width, width);
    pool_key_value = linear(base + "head.kv_proj", width, 2 * width);
    if (pack_projections) pool_key_value.weight = checkpoint.pack_q8(pool_key_value.weight);
    pool_output = linear(base + "head.o_proj", width, width);
    pool_up = linear(base + "head.fc1", width, intermediate);
    pool_down = linear(base + "head.fc2", intermediate, width);
    projection_in = linear("audio_projection.linear1", width, projection);
    projection_out = linear("audio_projection.linear2", projection, projection);
}

void Clap2::build_frontend(float fmin, float fmax) {
    constexpr int freqs = nfft / 2 + 1;
    std::array<float, bins + 2> edges;
    dense_mel.resize(freqs * bins);
    for (int i = 0; i < nfft; ++i)
        window[i] = 0.5f * (1.f - std::cos(2.f * static_cast<float>(std::numbers::pi) * float(i) / nfft));
    const float low = float(2595.0 * std::log10(1.0 + fmin / 700.0));
    const float high = float(2595.0 * std::log10(1.0 + fmax / 700.0));
    for (int i = 0; i < bins + 2; ++i) {
        const float m = low + (high - low) * float(i) / float(bins + 1);
        edges[i] = 700.f * (std::pow(10.f, m / 2595.f) - 1.f);
    }
    for (int f = 0; f < freqs; ++f) {
        for (int b = 0; b < bins; ++b) {
            const float hz = float(sample_rate / 2) * float(f) / float(freqs - 1);
            dense_mel[f * bins + b] = std::max(0.f, std::min((hz - edges[b]) / (edges[b + 1] - edges[b]),
                (edges[b + 2] - hz) / (edges[b + 2] - edges[b + 1])));
        }
    }

    for (int b = 0; b < bins; ++b) {
        int first = 0, last = freqs;
        while (first < last && dense_mel[first * bins + b] == 0.f) ++first;
        while (last > first && dense_mel[(last - 1) * bins + b] == 0.f) --last;
        auto &band = bands[b];
        band.first = first;
        for (int f = first; f < last; ++f) band.weights.push_back(dense_mel[f * bins + b]);
    }
}

const Patches &Clap2::preprocess(std::span<const float> pcm, FrontendScratch &scratch, uint32_t flags) const {
    const bool reference = flags & AE_REFERENCE_FRONTEND;
    auto &padded = scratch.padded_pcm;
    if (pcm.size() < nfft) {
        padded.assign(pcm.begin(), pcm.end());
        padded.resize(nfft, 0.f);
        pcm = padded;
    }
    // Ordinary PCM keeps both the float FFT and its squared magnitude in
    // range. Preserve the double-precision path for unusually large inputs.
    const bool simd_fft = (flags & AE_SIMD_FFT) &&
        std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::abs(value) <= 1.e15f; });
    const int samples = static_cast<int>(pcm.size()), frames = samples / hop + 1;
    constexpr int freqs = nfft / 2 + 1;
    auto &mel = scratch.mel;
    mel.resize(static_cast<size_t>(frames) * bins);
    std::array<float, freqs> power;

    auto &spectrum = scratch.spectrum;
    if (!simd_fft) spectrum.resize(nfft);
    for (int t = 0; t < frames; ++t) {
        const int start = t * hop - nfft / 2;
        const auto window_frame = [&](auto &output) {
            if (start >= 0 && start <= samples - nfft) {
                for (int i = 0; i < nfft; ++i)
                    output[i] = pcm[start + i] * window[i];
                return;
            }
            for (int i = 0; i < nfft; ++i) {
                int index = start + i;
                if (index < 0) index = -index;
                if (index >= samples) index = 2 * samples - 2 - index;
                output[i] = pcm[index] * window[i];
            }
        };
        if (simd_fft) {
            window_frame(scratch.real_fft.input);
            real_fft_power(scratch.real_fft, power);
        } else {
            window_frame(spectrum);
            fft(spectrum);
            for (int f = 0; f < freqs; ++f) {
                const float re = float(spectrum[f].real()), im = float(spectrum[f].imag());
                const float magnitude = std::sqrt(re * re + im * im);
                power[f] = magnitude * magnitude;
            }
        }
        for (int b = 0; b < bins; ++b) {
            float sum = 0;
            if (reference) {
                for (int f = 0; f < freqs; ++f) sum += power[f] * dense_mel[f * bins + b];
            } else {
                const auto &band = bands[b];
                for (size_t f = 0; f < band.weights.size(); ++f)
                    sum += power[band.first + f] * band.weights[f];
            }
            mel[t * bins + b] = 10.f * std::log10(std::max(sum, 1e-10f));
        }
    }

    const int time = (frames + patch - 1) / patch;
    const int rows = time * (bins / patch), columns = patch * patch;
    auto &result = scratch.patches;
    result.rows = rows;
    result.columns = columns;
    result.time = time;
    result.values.resize(static_cast<size_t>(rows) * columns);
    // The exporter pads the final patch with the clip's minimum mel value.
    const float floor = *std::min_element(mel.begin(), mel.end());
    for (int f = 0; f < bins / patch; ++f)
        for (int t = 0; t < time; ++t)
            for (int pf = 0; pf < patch; ++pf)
                for (int pt = 0; pt < patch; ++pt) {
                    const int frame = t * patch + pt;
                    result.values[(f * time + t) * columns + pf * patch + pt] =
                        frame < frames ? mel[frame * bins + f * patch + pf] : floor;
                }
    return result;
}

std::unique_ptr<Graph> Clap2::build(const Patches &patches, uint32_t flags, int threads) const {
    const bool flash = flags & AE_FLASH_ATTENTION;
    const bool fused = flags & AE_FUSED_ROPE;
    auto graph = std::make_unique<Graph>(flags & AE_FP16_MATMUL);
    auto &g = *graph;
    auto *c = g.ctx();
    const int width = shape.width, heads = shape.heads, intermediate = shape.intermediate;
    if (flash && (flags & AE_ARM_DOT_ATTENTION))
        g.arm_attention.emplace(width / heads, patches.rows + 1, std::min(heads, threads));
    auto *arm = g.arm_attention ? &*g.arm_attention : nullptr;
    const bool fused_block = (flags & AE_FUSED_TRANSFORMER_BLOCK) && arm && arm->available();
    g.patch_input = ggml_new_tensor_2d(c, GGML_TYPE_F32, patches.columns, patches.rows);
    ggml_set_input(g.patch_input);
    auto *x = g.linear(g.patch_input, patch_embedding);
    auto *reg = ggml_reshape_2d(c, g.weight(register_token), width, 1);
    x = rms(g, ggml_concat(c, reg, x, 1), patch_norm, epsilon);
    const auto rope = axial_rope(g, patches.rows + 1, heads, width, patches.time, theta);
    for (const auto &layer : layers) {
        auto *qkv = g.linear(rms(g, x, layer.input_norm, epsilon), layer.qkv);
        auto *q = rotate(g, qkv, 0, width, heads, rope, fused);
        auto *k = rotate(g, qkv, width, width, heads, rope, fused);
        auto *v = fused_block ? ggml_view_2d(c, qkv, width, qkv->ne[1], qkv->nb[1], 2 * width * qkv->nb[0])
                         : g.slice(qkv, 2 * width, width);
        auto *y = g.linear(attention(g, q, k, v, heads, flash, arm, fused_block), layer.attention_output);
        x = residual(g, x, y, layer.attention_scale, fused_block);

        auto *gu = g.linear(rms(g, x, layer.post_norm, epsilon), layer.gate_up);
        // The published Transformers GGUF stores the gate before the value.
        auto *activated = flags & AE_FUSED_SWIGLU ? ggml_swiglu(c, gu) :
            ggml_mul(c, ggml_silu(c, g.slice(gu, 0, intermediate)), g.slice(gu, intermediate, intermediate));
        y = g.linear(activated, layer.down);
        x = residual(g, x, y, layer.mlp_scale, fused_block);
    }

    x = rms(g, x, norm, epsilon);
    // Attentive pooling sees the patches and excludes the register token.
    x = ggml_cont(c, ggml_view_2d(c, x, width, x->ne[1] - 1, x->nb[1], x->nb[1]));
    auto *query = g.linear(ggml_reshape_2d(c, g.weight(probe), width, 1), pool_query);
    auto *kv = g.linear(x, pool_key_value);
    auto *y = g.linear(attention(g, query, g.slice(kv, 0, width), g.slice(kv, width, width), heads, flash), pool_output);
    auto *feedforward = g.linear(rms(g, y, pool_norm, epsilon), pool_up);
    y = ggml_add(c, y, g.linear(ggml_gelu_erf(c, feedforward), pool_down));
    y = g.linear(y, projection_in);
    y = g.linear(ggml_gelu_erf(c, y), projection_out);
    g.finish(ggml_l2_norm(c, y, 1e-12f));
    return graph;
}
}
