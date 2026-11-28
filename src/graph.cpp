// SPDX-License-Identifier: Apache-2.0
// Graph operations adapted from clap.cpp, Copyright 2026 clap.cpp Authors.
#include "graph.h"

#include <stdexcept>

namespace ae {
Graph::Graph(bool fp16) : fp16_matmul(fp16) {
    context.reset(ggml_init({2 * node_capacity * ggml_tensor_overhead() +
                             ggml_graph_overhead_custom(node_capacity, false), nullptr, true}));
    if (!context) throw std::bad_alloc();
}

ggml_tensor *Graph::input(std::span<const float> values, int columns, int rows) {
    auto *tensor = ggml_new_tensor_2d(ctx(), GGML_TYPE_F32, columns, rows);
    ggml_set_input(tensor);
    constants.push_back({tensor, {values.begin(), values.end()}});
    return tensor;
}

ggml_tensor *Graph::weight(ggml_tensor *source) {
    if (source->type == GGML_TYPE_F32) return source;
    if (const auto found = converted.find(source); found != converted.end()) return found->second;
    return converted.emplace(source, ggml_cast(ctx(), source, GGML_TYPE_F32)).first->second;
}

ggml_tensor *Graph::matmul(ggml_tensor *left, ggml_tensor *right) {
    auto *result = ggml_mul_mat(ctx(), left, right);
    ggml_prec_set_acc(result, GGML_PREC_F32);
    if (left->type == GGML_TYPE_F32) ggml_prec_set_src(result, GGML_PREC_F32, 1);
    return result;
}

ggml_tensor *Graph::linear(ggml_tensor *x, const Linear &weights) {
    const bool direct = fp16_matmul || ggml_is_quantized(weights.weight->type);
    auto *result = matmul(direct ? weights.weight : weight(weights.weight), x);
    if (weights.bias) result = ggml_add(ctx(), result, weight(weights.bias));
    return result;
}

ggml_tensor *Graph::slice(ggml_tensor *x, int first, int columns) {
    return ggml_cont(ctx(), ggml_view_2d(ctx(), x, columns, x->ne[1], x->nb[1], first * x->nb[0]));
}

void Graph::finish(ggml_tensor *result) {
    output = ggml_cont(ctx(), result);
    ggml_set_output(output);
    graph = ggml_new_graph_custom(ctx(), node_capacity, false);
    ggml_build_forward_expand(graph, output);
}

bool Graph::allocate(ggml_gallocr_t allocator) {
    return ggml_gallocr_alloc_graph(allocator, graph);
}

void Graph::execute(ggml_backend_t backend, std::span<const float> patches, std::span<float> result) {
    ggml_backend_tensor_set(patch_input, patches.data(), 0, patches.size_bytes());
    // The arena may recycle input storage during computation.
    for (const auto &constant : constants) {
        ggml_backend_tensor_set(constant.tensor, constant.values.data(), 0, constant.values.size() * sizeof(float));
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("ggml graph execution failed");
    ggml_backend_tensor_get(output, result.data(), 0, result.size_bytes());
}
}
