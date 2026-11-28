#pragma once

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

struct FrontendScratch {
    std::vector<float> padded_pcm;
    std::vector<float> mel;
    std::vector<std::complex<double>> spectrum;
    Patches patches;
};
}
