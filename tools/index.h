#pragma once

#include <cstdint>

namespace ae::tools {
int index_tracks(const char *checkpoint, const char *manifest, const char *output,
                 int workers, int threads, uint32_t flags, bool packed_q8);
}
