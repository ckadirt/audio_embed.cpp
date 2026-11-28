#pragma once

#include "audio.h"
#include "checkpoint.h"
#include "graph.h"

#include <array>
#include <memory>
#include <span>

namespace ae {
class Clap2 {
    Checkpoint checkpoint;

public:
    explicit Clap2(const char *path);
    static constexpr unsigned sample_rate = 32000;
    static constexpr size_t dimension = 224;
    const std::string revision;
    const Patches &preprocess(std::span<const float> pcm, FrontendScratch &scratch, bool reference) const;
    std::unique_ptr<Graph> build(const Patches &patches, bool flash, bool fp16_matmul) const;

private:
    struct Layer {
        ggml_tensor *input_norm;
        ggml_tensor *post_norm;
        ggml_tensor *attention_scale;
        ggml_tensor *mlp_scale;
        Linear qkv;
        Linear attention_output;
        Linear gate_up;
        Linear down;
    };

    static constexpr int width = 224, heads = 4, intermediate = 640, depth = 12;
    static constexpr int bins = 128, patch = 16, nfft = 1024, hop = 320;
    std::vector<Layer> layers;
    Linear patch_embedding, pool_query, pool_key_value, pool_output, pool_up, pool_down;
    Linear projection_in, projection_out;
    ggml_tensor *register_token, *patch_norm, *norm, *probe, *pool_norm;
    float epsilon, theta;
    struct MelBand {
        int first;
        std::vector<float> weights;
    };
    std::array<float, nfft> window;
    std::array<MelBand, bins> bands;
    std::vector<float> dense_mel;
    void build_frontend(float fmin, float fmax);
};
}
