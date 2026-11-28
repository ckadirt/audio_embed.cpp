#pragma once

#include <ggml-backend.h>
#include <gguf.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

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
    static bool q8_available();
    void initialize_q8(size_t matrices);
    ggml_tensor *pack_q8(const ggml_tensor *weight);

private:
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> quantized{nullptr, ggml_free};
    std::vector<Buffer> quant_buffers;
    ggml_backend_buffer_type_t q8_buffer_type = nullptr;

    std::unique_ptr<Mapping> mapping;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header{nullptr, gguf_free};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{nullptr, ggml_free};
    Buffer mapped_weights{nullptr, ggml_backend_buffer_free};
};
}
