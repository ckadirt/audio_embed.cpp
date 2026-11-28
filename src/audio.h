#pragma once

#include <complex>
#include <span>
#include <vector>

namespace ae {
void fft(std::vector<std::complex<double>> &values);
std::vector<float> resample(std::span<const float> pcm, unsigned from, unsigned to);

struct Patches {
    std::vector<float> values;
    int rows;
    int columns;
    int time;
};
}
