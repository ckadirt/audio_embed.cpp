#pragma once

#include <array>
#include <complex>
#include <span>
#include <vector>

namespace ae {
void fft(std::vector<std::complex<double>> &values);
std::vector<float> resample(std::span<const float> pcm, unsigned from, unsigned to);

struct Patches {
    std::vector<float> values;
    int rows = 0;
    int columns = 0;
    int time = 0;
};

struct RealFftScratch {
    static constexpr size_t size = 1024;
    alignas(64) std::array<float, size> input;
    alignas(64) std::array<float, size> output;
    alignas(64) std::array<float, size> work;
};

void real_fft_power(RealFftScratch &scratch, std::span<float, RealFftScratch::size / 2 + 1> power);

struct FrontendScratch {
    RealFftScratch real_fft;
    std::vector<float> padded_pcm;
    std::vector<float> mel;
    std::vector<std::complex<double>> spectrum;
    Patches patches;
};
}
