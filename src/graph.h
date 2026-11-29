#pragma once

#include "attention_cpu.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace ae {
struct Linear {
    ggml_tensor *weight;
    ggml_tensor *bias;
};

class Graph {
public:
    explicit Graph(bool fp16_matmul);
    ggml_context *ctx() const { return context.get(); }
    ggml_tensor *input(std::span<const float> values, int columns, int rows);
    ggml_tensor *weight(ggml_tensor *source);
    ggml_tensor *matmul(ggml_tensor *weight, ggml_tensor *input);
    ggml_tensor *linear(ggml_tensor *input, const Linear &weights);
    ggml_tensor *slice(ggml_tensor *x, int first, int columns);
    void finish(ggml_tensor *result);
    bool allocate(ggml_gallocr_t allocator);
    void execute(ggml_backend_t backend, std::span<const float> patches, std::span<float> result);

    ggml_tensor *patch_input = nullptr;
    std::optional<ArmAttention> arm_attention;

private:
    const bool fp16_matmul;
    static constexpr size_t node_capacity = 4096;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
    std::unordered_map<ggml_tensor *, ggml_tensor *> converted;
    struct Constant {
        ggml_tensor *tensor;
        std::vector<float> values;
    };
    std::vector<Constant> constants;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *output = nullptr;
};
}
