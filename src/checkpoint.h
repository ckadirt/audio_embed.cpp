#pragma once

#include <ggml-backend.h>
#include <gguf.h>

#include <initializer_list>
#include <memory>
#include <string>

namespace ae {
class Mapping {
public:
    Mapping(int fd, size_t size);
    ~Mapping();
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    void *data;
    size_t size;
};

class Checkpoint {
public:
    explicit Checkpoint(const char *path);
    std::string metadata(const char *key, bool required = true) const;
    ggml_tensor *tensor(const std::string &name, std::initializer_list<int64_t> dims) const;

private:
    std::unique_ptr<Mapping> mapping;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header{nullptr, gguf_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> mapped_weights{
        nullptr, ggml_backend_buffer_free};
};
}
