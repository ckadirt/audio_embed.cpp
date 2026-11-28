#include "clap2.h"

#include <ggml-cpu.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: ae_tower_test MODEL GOLDEN_JSON\n";
        return 2;
    }
    try {
        ae::Clap2 model(argv[1]);
        std::ifstream manifest(argv[2]);
        const auto golden = nlohmann::json::parse(manifest);
        const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(
            ggml_backend_cpu_init(), ggml_backend_free);
        const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> arena(
            ggml_gallocr_new(ggml_backend_cpu_buffer_type()), ggml_gallocr_free);
        if (!cpu || !arena) throw std::runtime_error("failed to initialize CPU test backend");
        ggml_backend_cpu_set_n_threads(cpu.get(), 2);
        for (const auto &test : golden.at("tower")) {
            const int time = test.at("time");
            const auto expected = test.at("pytorch").get<std::vector<float>>();
            if (expected.size() != ae::Clap2::dimension || time < 1 || time > 188)
                throw std::runtime_error("invalid tower fixture");
            const int rows = 8 * time, columns = 256;
            ae::Patches patches{std::vector<float>(rows * columns), rows, columns, time};
            for (int row = 0; row < rows; ++row) {
                for (int col = 0; col < columns; ++col)
                    patches.values[row * columns + col] = float((row * 13 + col * 17) % 257 - 128) / 7;
            }
            auto graph = model.build(patches, false, false);
            if (!graph->allocate(arena.get())) throw std::bad_alloc();
            std::vector<float> actual(ae::Clap2::dimension);
            graph->execute(cpu.get(), patches.values, actual);
            double cosine = 0, squared_norm = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                cosine += double(actual[i]) * expected[i];
                squared_norm += double(actual[i]) * actual[i];
            }
            if (!std::isfinite(cosine) || cosine < .99999 || std::abs(squared_norm - 1.0) > 1e-6)
                throw std::runtime_error("identical-patch CLAP2 tower parity failed");
            std::cout.precision(9);
            std::cout << rows << " identical input patches, cosine " << cosine << '\n';
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
