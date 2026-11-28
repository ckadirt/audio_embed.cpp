// SPDX-License-Identifier: Apache-2.0
// GGUF mapping and tensor validation adapted from clap.cpp, Copyright 2026 clap.cpp Authors.
#include "checkpoint.h"

#include <cstdio>
#include <stdexcept>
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
}
