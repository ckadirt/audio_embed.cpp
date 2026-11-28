#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ae::tools {
struct Clip {
    std::vector<float> pcm;
    uint32_t sample_rate;
};

class Decoder {
public:
    explicit Decoder(const std::string &path);
    ~Decoder();
    double duration() const;
    Clip read(double start_seconds, double seconds);

private:
    struct State;
    std::unique_ptr<State> state;
};
}
