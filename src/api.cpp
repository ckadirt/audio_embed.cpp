#include "audio_embed.h"
#include "clap2.h"

#include <ggml-cpu.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <thread>

struct ae_model {
    std::shared_ptr<const ae::Clap2> model;
};

struct ae_context {
    ae_context(std::shared_ptr<const ae::Clap2> model, int threads, uint32_t options)
        : model(std::move(model)), embedding(this->model->dimension()),
          threads(threads ? threads : static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 4u))),
          flags(options) {
        if (!backend) throw std::runtime_error("could not start ggml CPU backend");
        if (!arena) throw std::bad_alloc();
        ggml_backend_cpu_set_n_threads(backend.get(), this->threads);
    }

    std::shared_ptr<const ae::Clap2> model;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend{ggml_backend_cpu_init(), ggml_backend_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> arena{
        ggml_gallocr_new(ggml_backend_cpu_buffer_type()), ggml_gallocr_free};
    std::unique_ptr<ae::Graph> graph;
    ae::FrontendScratch scratch;
    std::vector<float> embedding;
    int rows = 0;
    const int threads;
    const uint32_t flags;
    ae_timing timing{};
};

namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

thread_local char last_error[512]{};

ae_status error(ae_status status, const char *message) {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
    return status;
}

template<class F>
ae_status invoke(ae_status failure, F &&action) {
    last_error[0] = '\0';
    try {
        action();
        return AE_OK;
    } catch (const std::bad_alloc &) {
        return error(AE_OUT_OF_MEMORY, "out of memory");
    } catch (const std::exception &failure_info) {
        return error(failure, failure_info.what());
    } catch (...) {
        return error(failure, "unknown native error");
    }
}
ae_status load_model(const char *path, ae_model **out, ae::WeightPacking packing) {
    if (out) *out = nullptr;
    if (!path || !*path || !out) return error(AE_INVALID_ARGUMENT, "model path and output are required");
    return invoke(AE_MODEL_ERROR, [&] { *out = new ae_model{std::make_shared<ae::Clap2>(path, packing)}; });
}
}

extern "C" {
const char *ae_last_error(void) { return last_error; }

ae_status ae_model_load(const char *path, ae_model **out) { return load_model(path, out, ae::WeightPacking::mapped); }

ae_status ae_model_load_q8(const char *path, ae_model **out) {
    return load_model(path, out, ae::WeightPacking::transformer_q8);
}

ae_status ae_model_load_q8_projections(const char *path, ae_model **out) {
    return load_model(path, out, ae::WeightPacking::projections_q8);
}

int ae_model_q8_available(void) {
    try { return ae::Clap2::q8_available(); }
    catch (...) { return 0; }
}

void ae_model_free(ae_model *model) { delete model; }
size_t ae_model_dimension(const ae_model *model) { return model ? model->model->dimension() : 0; }
const char *ae_model_revision(const ae_model *model) { return model ? model->model->revision.c_str() : ""; }

ae_status ae_context_create(const ae_model *model, int32_t threads, ae_context **out) {
    return ae_context_create_with_flags(model, threads, 0, out);
}

ae_status ae_context_create_with_flags(const ae_model *model, int32_t threads, uint32_t flags, ae_context **out) {
    if (out) *out = nullptr;
    constexpr uint32_t options = AE_REFERENCE_FRONTEND | AE_FLASH_ATTENTION | AE_FP16_MATMUL |
                                 AE_FUSED_ROPE | AE_SIMD_FFT | AE_FUSED_SWIGLU | AE_ARM_DOT_ATTENTION |
                                 AE_FUSED_TRANSFORMER_BLOCK;
    if (!model || !out || threads < 0 || threads > 64 || (flags & ~options))
        return error(AE_INVALID_ARGUMENT, "invalid context model, output, thread count or flags");
    return invoke(AE_RUNTIME_ERROR, [&] { *out = new ae_context(model->model, threads, flags); });
}

ae_timing ae_context_last_timing(const ae_context *context) { return context ? context->timing : ae_timing{}; }

void ae_context_free(ae_context *context) { delete context; }

ae_status ae_encode_pcm(ae_context *context, const float *pcm, size_t samples,
                        uint32_t sample_rate, float *out, size_t capacity) {
    if (!context || !pcm || !out || capacity < context->model->dimension())
        return error(AE_INVALID_ARGUMENT, "context, input, and a full output buffer are required");
    if (sample_rate < 8000 || sample_rate > 192000 || samples == 0 || samples > 30 * sample_rate)
        return error(AE_INVALID_ARGUMENT, "PCM must be 8–192 kHz and at most 30 seconds");
    if (!std::all_of(pcm, pcm + samples, [](float x) { return std::isfinite(x); }))
        return error(AE_INVALID_ARGUMENT, "PCM samples must be finite");

    return invoke(AE_RUNTIME_ERROR, [&] {
        const auto started = Clock::now();
        auto input = std::span(pcm, samples);
        std::vector<float> resampled;
        if (sample_rate != ae::Clap2::sample_rate) {
            resampled = ae::resample(input, sample_rate, ae::Clap2::sample_rate);
            input = resampled;
        }
        const auto frontend_started = Clock::now();
        const auto &patches = context->model->preprocess(input, context->scratch,
                                                         context->flags);
        const auto setup_started = Clock::now();
        if (!context->graph || context->rows != patches.rows) {
            context->graph.reset();
            auto graph = context->model->build(patches, context->flags, context->threads);
            if (!graph->allocate(context->arena.get())) throw std::bad_alloc();
            context->rows = patches.rows;
            context->graph = std::move(graph);
        }
        auto &result = context->embedding;
        const auto execution_started = Clock::now();
        context->graph->execute(context->backend.get(), patches.values, result);
        if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("non-finite embedding");
        const auto finished = Clock::now();
        context->timing = {seconds(started, frontend_started), seconds(frontend_started, setup_started),
                           seconds(setup_started, execution_started), seconds(execution_started, finished)};
        std::copy(result.begin(), result.end(), out);
    });
}
}
