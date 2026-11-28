// SPDX-License-Identifier: Apache-2.0
// Audio routines adapted from clap.cpp, Copyright 2026 clap.cpp Authors.
#include "audio.h"

#include "miniaudio_config.h"
#include "pffft.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace ae {
void fft(std::vector<std::complex<double>> &values) {
    if (values.size() != 1024) throw std::invalid_argument("CLAP2 expects a 1024-point FFT");
    struct Plan {
        std::array<size_t, 1024> reversed{};
        std::array<std::complex<double>, 1023> twiddles{};
        Plan() {
            for (size_t i = 1, j = 0; i < reversed.size(); ++i) {
                size_t bit = reversed.size() >> 1;
                for (; j & bit; bit >>= 1) j ^= bit;
                j ^= bit;
                reversed[i] = j;
            }
            for (size_t len = 2; len <= reversed.size(); len <<= 1) {
                const auto root = std::polar(1.0, -2 * std::numbers::pi / static_cast<double>(len));
                std::complex<double> weight(1);
                for (size_t j = 0; j < len / 2; ++j) {
                    twiddles[len / 2 - 1 + j] = weight;
                    weight *= root;
                }
            }
        }
    };
    static const Plan plan;
    for (size_t i = 0; i < plan.reversed.size(); ++i) {
        if (i < plan.reversed[i]) std::swap(values[i], values[plan.reversed[i]]);
    }
    for (size_t len = 2; len <= values.size(); len <<= 1) {
        for (size_t i = 0; i < values.size(); i += len) {
            for (size_t j = 0; j < len / 2; ++j) {
                const auto u = values[i + j];
                const auto v = values[i + j + len / 2] * plan.twiddles[len / 2 - 1 + j];
                values[i + j] = u + v;
                values[i + j + len / 2] = u - v;
            }
        }
    }
}

void real_fft_power(RealFftScratch &scratch, std::span<float, RealFftScratch::size / 2 + 1> power) {
    static const std::unique_ptr<PFFFT_Setup, decltype(&pffft_destroy_setup)> setup(
        pffft_new_setup(RealFftScratch::size, PFFFT_REAL), pffft_destroy_setup);
    if (!setup) throw std::bad_alloc();
    pffft_transform_ordered(setup.get(), scratch.input.data(), scratch.output.data(), scratch.work.data(),
                            PFFFT_FORWARD);
    const auto &out = scratch.output;
    // For ordered real FFTs, PFFFT puts real DC and Nyquist in the first pair.
    power.front() = out[0] * out[0];
    power.back() = out[1] * out[1];
    for (size_t k = 1; k + 1 < power.size(); ++k) {
        const float real = out[2 * k], imag = out[2 * k + 1];
        power[k] = real * real + imag * imag;
    }
}

std::vector<float> resample(std::span<const float> pcm, unsigned from, unsigned to) {
    // Round duration up to the next output sample, using bounded integer math.
    const auto frames =
        (static_cast<std::uint64_t>(pcm.size()) * to + from - 1) / from;
    std::vector<float> output(static_cast<size_t>(frames));

    auto config = ma_resampler_config_init(ma_format_f32, 1, static_cast<ma_uint32>(from),
                                           static_cast<ma_uint32>(to), ma_resample_algorithm_linear);
    // Use miniaudio's highest built-in LPF order to suppress downsampling aliases.
    config.linear.lpfOrder = MA_MAX_FILTER_ORDER;
    ma_resampler resampler{};
    if (ma_resampler_init(&config, nullptr, &resampler) != MA_SUCCESS)
        throw std::runtime_error("Cannot initialize audio resampler");
    const auto close = [](ma_resampler *value) { ma_resampler_uninit(value, nullptr); };
    const std::unique_ptr<ma_resampler, decltype(close)> guard(&resampler, close);

    // This is a causal linear + LPF resampler, not the previous zero-phase sinc.
    // Keep its startup latency, but preserve ceil(duration * target rate). If
    // the last fractional frame needs lookahead, extend the final input value
    // rather than inserting silence or returning a short output.
    size_t consumed = 0, written = 0;
    const std::vector<float> tail(4096, pcm.back());
    while (written < output.size()) {
        const bool flushing = consumed == pcm.size();
        ma_uint64 input_frames = flushing ? tail.size() : pcm.size() - consumed;
        ma_uint64 output_frames = output.size() - written;
        const float *input = flushing ? tail.data() : pcm.data() + consumed;
        if (ma_resampler_process_pcm_frames(&resampler, input, &input_frames, output.data() + written,
                                            &output_frames) != MA_SUCCESS)
            throw std::runtime_error("Cannot resample audio");
        if (!input_frames && !output_frames)
            throw std::runtime_error("Audio resampler made no progress");
        if (!flushing)
            consumed += static_cast<size_t>(input_frames);
        written += static_cast<size_t>(output_frames);
    }
    if (!std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Non-finite resampled audio sample");
    return output;
}
}
