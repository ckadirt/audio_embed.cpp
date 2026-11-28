// SPDX-License-Identifier: Apache-2.0
// GGUF mapping and tensor validation adapted from clap.cpp, Copyright 2026 clap.cpp Authors.
#include "checkpoint.h"

#include <ggml-cpu.h>

#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>

namespace ae {
Mapping::Mapping(int fd, size_t bytes)
    : data(mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0)), size(bytes) {
    if (data == MAP_FAILED) throw std::runtime_error("could not map GGUF");
}
Mapping::~Mapping() { munmap(data, size); }

Checkpoint::Checkpoint(const char *path) {
    const auto close = [](FILE *file) { fclose(file); };
    const std::unique_ptr<FILE, decltype(close)> file(fopen(path, "rb"), close);
    if (!file) throw std::runtime_error("could not open GGUF");
    struct stat info {};
    const int fd = fileno(file.get());
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 24)
        throw std::runtime_error("invalid GGUF file");
    ggml_context *storage = nullptr;
    header.reset(gguf_init_from_file_ptr(file.get(), {true, &storage}));
    tensors.reset(storage);
    if (!header || !tensors) throw std::runtime_error("could not parse GGUF");
    if (metadata("general.architecture") != "clap2")
        throw std::runtime_error("expected a CLAP2 GGUF");

    mapping = std::make_unique<Mapping>(fd, static_cast<size_t>(info.st_size));
    mapped_weights.reset(ggml_backend_cpu_buffer_from_ptr(mapping->data, mapping->size));
    if (!mapped_weights) throw std::runtime_error("could not bind mapped weights");
    ggml_backend_buffer_set_usage(mapped_weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const size_t data_offset = gguf_get_data_offset(header.get());
    if (data_offset > mapping->size) throw std::runtime_error("truncated GGUF");
    for (int64_t i = 0; i < gguf_get_n_tensors(header.get()); ++i) {
        auto *weight = ggml_get_tensor(tensors.get(), gguf_get_tensor_name(header.get(), i));
        if (!weight || (weight->type != GGML_TYPE_F16 && weight->type != GGML_TYPE_F32))
            throw std::runtime_error("expected F16 or F32 tensors in the CLAP2 GGUF");
        const size_t offset = gguf_get_tensor_offset(header.get(), i);
        if (offset > mapping->size - data_offset ||
            ggml_nbytes(weight) > mapping->size - data_offset - offset)
            throw std::runtime_error("truncated GGUF tensor data");
        auto *address = static_cast<char *>(mapping->data) + data_offset + offset;
        if (reinterpret_cast<uintptr_t>(address) % alignof(float) != 0)
            throw std::runtime_error("unaligned GGUF tensor data");
        if (ggml_backend_tensor_alloc(mapped_weights.get(), weight, address) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("could not bind GGUF tensor");
    }
}

std::string Checkpoint::metadata(const char *key, bool required) const {
    const auto index = gguf_find_key(header.get(), key);
    if (index < 0 && !required) return {};
    if (index < 0 || gguf_get_kv_type(header.get(), index) != GGUF_TYPE_STRING)
        throw std::runtime_error(std::string("missing string metadata ") + key);
    return gguf_get_val_str(header.get(), index);
}

ggml_tensor *Checkpoint::tensor(const std::string &name, std::initializer_list<int64_t> dims) const {
    auto *weight = ggml_get_tensor(tensors.get(), name.c_str());
    if (!weight) throw std::runtime_error("missing tensor " + name);
    size_t axis = 0;
    for (const auto size : dims) {
        if (weight->ne[axis++] != size) throw std::runtime_error("unexpected shape for " + name);
    }
    for (; axis < GGML_MAX_DIMS; ++axis) {
        if (weight->ne[axis] != 1) throw std::runtime_error("unexpected rank for " + name);
    }
    return weight;
}

namespace {
// KleidiAI's microkernels have their own ISA targets, independent of the
// generic ggml CPU build. Query the CPU that will actually run them.
bool runtime_dotprod() {
#if defined(__aarch64__) && defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    return ggml_cpu_has_dotprod() != 0;
#endif
}

ggml_backend_buffer_type_t packed_weight_buffer() {
    if (!runtime_dotprod()) return nullptr;
    const auto registry = ggml_backend_cpu_reg();
    const auto extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_dev_get_extra_bufts"));
    if (extra) {
        auto *types = extra(ggml_backend_reg_dev_get(registry, 0));
        for (; types && *types; ++types) {
            if (std::string_view(ggml_backend_buft_name(*types)) == "CPU_KLEIDIAI") {
                return *types;
            }
        }
    }
    return nullptr;
}
}

bool Checkpoint::q8_available() {
    return packed_weight_buffer() != nullptr;
}

void Checkpoint::initialize_q8(size_t matrices) {
    q8_buffer_type = packed_weight_buffer();
    if (!q8_buffer_type) throw std::runtime_error("packed Q8 requires KleidiAI with Arm dot-product support");

    quantized.reset(ggml_init({matrices * ggml_tensor_overhead(), nullptr, true}));
    if (!quantized) throw std::bad_alloc();
    quant_buffers.reserve(matrices);
}

ggml_tensor *Checkpoint::pack_q8(const ggml_tensor *weight) {
    const int64_t columns = weight->ne[0], rows = weight->ne[1];
    if (columns % ggml_blck_size(GGML_TYPE_Q8_0) != 0)
        throw std::runtime_error("transformer weight columns must align to the Q8 block size");
    auto *packed = ggml_new_tensor_2d(quantized.get(), GGML_TYPE_Q8_0, columns, rows);
    std::vector<float> values(ggml_nelements(weight));
    if (weight->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t *>(weight->data), values.data(), values.size());
    } else {
        ggml_backend_tensor_get(weight, values.data(), 0, ggml_nbytes(weight));
    }
    std::vector<std::byte> quantized_rows(ggml_nbytes(packed));
    const auto written = ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), quantized_rows.data(),
                                             0, rows, columns, nullptr);
    if (written != quantized_rows.size()) throw std::runtime_error("unexpected Q8 weight size");

    const auto bytes = ggml_backend_buft_get_alloc_size(q8_buffer_type, packed);
    Buffer buffer(ggml_backend_buft_alloc_buffer(q8_buffer_type, bytes), ggml_backend_buffer_free);
    if (!buffer) throw std::bad_alloc();
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(buffer.get(), packed, ggml_backend_buffer_get_base(buffer.get())) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("could not bind Q8 transformer weight");
    ggml_backend_tensor_set(packed, quantized_rows.data(), 0, quantized_rows.size());
    quant_buffers.push_back(std::move(buffer));
    return packed;
}
}
