// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ggml.h>

#include <cstdint>
#include <vector>

namespace ae {
class ArmAttention {
public:
    ArmAttention(int dim, int tokens, int workers);
    bool available() const { return !scratch.empty(); }

    ggml_tensor *append(ggml_context *ctx, ggml_tensor *query, ggml_tensor *key, ggml_tensor *value);

private:
    struct Scratch {
        std::vector<float> value, scores, key_scales;
        std::vector<int8_t> packed_key;
        std::vector<uint8_t> packed_value, probability_low, probability_high;
    };
    static void compute(ggml_tensor *dst, int thread, int threads, void *userdata);
    std::vector<Scratch> scratch;
};
}
