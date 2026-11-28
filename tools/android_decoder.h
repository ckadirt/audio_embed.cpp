#pragma once

#include "decoder.h"

#include <memory>

namespace ae::tools {
class AndroidDecoder {
public:
    explicit AndroidDecoder(const std::string &path);
    ~AndroidDecoder();
    double duration() const;
    Clip read(double start, double seconds);

private:
    struct State;
    std::unique_ptr<State> state;
};
}
