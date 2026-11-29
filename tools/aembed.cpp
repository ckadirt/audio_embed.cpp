#include "audio_embed.h"
#include "decoder.h"
#include "index.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<ae_model, decltype(&ae_model_free)>;
using Context = std::unique_ptr<ae_context, decltype(&ae_context_free)>;

void require(ae_status status) {
    if (status != AE_OK) throw std::runtime_error(ae_last_error());
}

int number(const char *s, int minimum, int maximum) {
    const std::string_view text = s;
    int result;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        result < minimum || result > maximum) throw std::invalid_argument("invalid numeric argument");
    return result;
}

ae::tools::WeightMode weight_mode(std::string_view mode) {
    if (mode == "q8" || (mode == "auto" && ae_model_q8_available()))
        return {ae_model_load_q8, "packed-q8"};
    if (mode == "q8-projections" || (mode == "auto-projections" && ae_model_q8_available()))
        return {ae_model_load_q8_projections, "packed-q8-projections"};
    if (mode == "auto" || mode == "auto-projections") return {};
    throw std::invalid_argument("weight format must be q8, auto, q8-projections or auto-projections");
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

long peak_rss_kib() {
    rusage stats{};
    if (getrusage(RUSAGE_SELF, &stats) != 0) throw std::runtime_error("could not measure peak RSS");
#ifdef __APPLE__
    return stats.ru_maxrss / 1024;
#else
    return stats.ru_maxrss;
#endif
}

void print_vector(const std::vector<float> &values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

void usage() {
    std::cout << "Usage: aembed embed MODEL AUDIO [THREADS] [FLAGS] [WEIGHTS]\n"
                 "       aembed bench MODEL AUDIO [REPEATS] [THREADS] [FLAGS] [WEIGHTS]\n"
                 "       aembed index MODEL NUL_MANIFEST OUTPUT [WORKERS] [THREADS] [FLAGS] [WEIGHTS]\n"
                 "WEIGHTS: q8, auto, q8-projections or auto-projections\n";
}
}

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            usage();
            return 0;
        }
        if (argc >= 2 && std::string_view(argv[1]) == "index") {
            if (argc < 5 || argc > 9) {
                usage();
                return 2;
            }
            return ae::tools::index_tracks(argv[2], argv[3], argv[4],
                argc > 5 ? number(argv[5], 1, 8) : 2,
                argc > 6 ? number(argv[6], 1, 16) : 2,
                argc > 7 ? number(argv[7], 0, 511) : 0,
                argc > 8 ? weight_mode(argv[8]) : ae::tools::WeightMode{});
        }
        if (argc < 4 || argc > 8) {
            usage();
            return 2;
        }
        const std::string_view command = argv[1];
        const bool bench = command == "bench";
        if ((!bench && command != "embed") || (!bench && argc > 7)) {
            usage();
            return 2;
        }
        const int repeats = bench && argc > 4 ? number(argv[4], 1, 10000) : 1;
        const int thread_arg = bench ? 5 : 4;
        const int threads = argc > thread_arg ? number(argv[thread_arg], 0, 64) : 0;
        const uint32_t flags = argc > thread_arg + 1 ? number(argv[thread_arg + 1], 0, 511) : 0;
        const auto load_started = Clock::now();
        ae_model *loaded = nullptr;
        const auto weights = argc > thread_arg + 2 ? weight_mode(argv[thread_arg + 2]) : ae::tools::WeightMode{};
        require(weights.load(argv[2], &loaded));
        const Model model(loaded, ae_model_free);
        const auto load_seconds = elapsed(load_started);
        ae_context *created = nullptr;
        require(ae_context_create_with_flags(model.get(), threads, flags, &created));
        const Context context(created, ae_context_free);

        const auto decode_started = Clock::now();
        ae::tools::Decoder decoder(argv[3]);
        const auto clip = decoder.read(0, std::min(decoder.duration(), 30.0));
        const auto decode_seconds = elapsed(decode_started);
        std::vector<float> out(ae_model_dimension(model.get()));
        auto encode = [&] {
            auto start = Clock::now();
            require(ae_encode_pcm(context.get(), clip.pcm.data(), clip.pcm.size(), clip.sample_rate,
                                  out.data(), out.size()));
            return elapsed(start);
        };

        std::cout << std::setprecision(9);
        if (!bench) {
            encode();
            print_vector(out);
        } else {
            const auto warmup = encode();
            std::vector<double> times(repeats);
            std::generate(times.begin(), times.end(), encode);
            std::sort(times.begin(), times.end());
            const auto percentile = [&](size_t p) { return times[(times.size() * p + 99) / 100 - 1]; };
            const auto stages = ae_context_last_timing(context.get());
            std::cout << "{\"model_revision\":" << std::quoted(ae_model_revision(model.get()))
                      << ",\"frontend\":" << std::quoted(out.size() == 224 ? "clap2-xxs-v1" : "clap2-v1")
                      << ",\"repeats\":" << repeats
                      << ",\"load_s\":" << load_seconds << ",\"decode_s\":" << decode_seconds
                      << ",\"flags\":" << flags << ",\"last_resample_s\":" << stages.resample_s
                      << ",\"last_frontend_s\":" << stages.frontend_s << ",\"last_graph_setup_s\":" << stages.graph_setup_s
                      << ",\"last_graph_s\":" << stages.graph_execute_s
                      << ",\"warmup_s\":" << warmup << ",\"p50_s\":" << percentile(50)
                      << ",\"p95_s\":" << percentile(95) << ",\"peak_rss_kib\":" << peak_rss_kib()
                      << ",\"embedding\":";
            print_vector(out);
            std::cout << '}';
        }
        std::cout << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
