#pragma once

#include "audio_embed.h"

#include <cstdint>

namespace ae::tools {
struct WeightMode {
    decltype(&ae_model_load) load = ae_model_load;
    const char *resume_format = nullptr;
};

int index_tracks(const char *checkpoint, const char *manifest, const char *output,
                 int workers, int threads, uint32_t flags, WeightMode weights);
}
