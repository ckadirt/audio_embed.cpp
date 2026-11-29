// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ggml-cpu.h>

#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace ae {
inline bool runtime_dotprod() {
#if defined(__aarch64__) && defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    return ggml_cpu_has_dotprod() != 0;
#endif
}
}
