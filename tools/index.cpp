#include "index.h"

#include "audio_embed.h"
#include "decoder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <unistd.h>

namespace ae::tools {
namespace {
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using Context = std::unique_ptr<ae_context, decltype(&ae_context_free)>;

constexpr std::string_view xxs_policy = "clap2-xxs-v1/3x10-10-50-90/l2-mean";
constexpr std::string_view family_policy = "clap2-v1/3x10-10-50-90/l2-mean";

void require(ae_status status) {
    if (status != AE_OK) throw std::runtime_error(ae_last_error());
}

json file_stamp(const fs::path &path) {
    return {{"bytes", fs::file_size(path)}, {"mtime_ticks", fs::last_write_time(path).time_since_epoch().count()}};
}

void write_json(const fs::path &path, const json &value) {
    const fs::path temporary = path.string() + ".tmp";
    std::ofstream stream(temporary);
    stream << value.dump() << '\n';
    stream.close();
    if (!stream) throw std::runtime_error("failed to write index result");
    fs::rename(temporary, path);
}

json read_json(const fs::path &path) {
    std::ifstream stream(path);
    return json::parse(stream);
}

class OutputLock {
public:
    explicit OutputLock(const fs::path &path) : fd(open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600)) {
        if (fd < 0) throw std::runtime_error("cannot open index output lock");
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            close(fd);
            throw std::runtime_error("index output is already in use");
        }
    }
    OutputLock(const OutputLock &) = delete;
    OutputLock &operator=(const OutputLock &) = delete;
    ~OutputLock() { close(fd); }
private:
    int fd;
};

struct Track {
    size_t id;
    fs::path output;
    json input_stamp;
    double duration;
    std::vector<double> offsets;
    std::vector<Clip> clips;
};

class Queue {
public:
    bool push(Track item) {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return closed || tracks.size() < 2; });
        if (closed) return false;
        tracks.push_back(std::move(item));
        ready.notify_all();
        return true;
    }

    bool pop(Track &item) {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return closed || !tracks.empty(); });
        if (tracks.empty()) return false;
        item = std::move(tracks.front());
        tracks.pop_front();
        ready.notify_all();
        return true;
    }

    void close() {
        const std::lock_guard lock(mutex);
        closed = true;
        ready.notify_all();
    }

private:
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<Track> tracks;
    bool closed = false;
};

Track sample(size_t id, const fs::path &out, const std::string &path, json stamp) {
    Decoder decoder(path);
    const double duration = decoder.duration();
    Track track{id, out, std::move(stamp), duration, {}, {}};
    const double length = std::min(duration, 10.0);
    if (duration <= 10.0) {
        track.offsets = {0.0};
    } else {
        const double available = duration - 10.0;
        track.offsets = {.1 * available, .5 * available, .9 * available};
    }
    for (const double offset : track.offsets) track.clips.push_back(decoder.read(offset, length));
    if (file_stamp(path) != track.input_stamp) throw std::runtime_error("source changed during decoding");
    return track;
}

std::vector<float> pool(ae_context *context, size_t dimension, const Track &track) {
    std::vector<float> vector(dimension);
    std::vector<double> total(dimension);
    for (const auto &clip : track.clips) {
        require(ae_encode_pcm(context, clip.pcm.data(), clip.pcm.size(), clip.sample_rate, vector.data(), dimension));
        for (size_t i = 0; i < dimension; ++i) total[i] += vector[i];
    }
    double squared = 0;
    for (const double value : total) squared += value * value;
    const double norm = std::sqrt(squared);
    if (!std::isfinite(norm) || norm == 0) throw std::runtime_error("invalid pooled embedding");
    for (size_t i = 0; i < dimension; ++i) vector[i] = static_cast<float>(total[i] / norm);
    return vector;
}

bool valid_previous(const json &record, size_t id, const json &stamp, size_t dimension) {
    if (record.at("id") != id || record.at("source") != stamp) return false;
    const auto &embedding = record.at("embedding");
    if (!embedding.is_array() || embedding.size() != dimension) return false;
    double squared = 0;
    for (const auto &value : embedding) {
        if (!value.is_number()) return false;
        const double component = value.get<double>();
        squared += component * component;
    }
    return std::isfinite(squared) && std::abs(squared - 1.0) < 1e-4;
}

long peak_rss() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return -1;
#ifdef __APPLE__
    return usage.ru_maxrss / 1024;
#else
    return usage.ru_maxrss;
#endif
}
}

int index_tracks(const char *checkpoint, const char *manifest, const char *output,
                 int workers, int threads, uint32_t flags, bool packed_q8) {
    // A NUL-separated manifest preserves spaces and newlines in track paths.
    std::ifstream list(manifest, std::ios::binary);
    if (!list) throw std::runtime_error("cannot read audio manifest");
    std::vector<std::string> paths;
    std::set<std::string> seen;
    for (std::string path; std::getline(list, path, '\0');) {
        if (list.eof()) throw std::runtime_error("manifest must end with a NUL separator");
        if (!path.empty() && seen.insert(path).second) paths.push_back(std::move(path));
    }
    if (paths.empty()) throw std::runtime_error("no audio files in manifest");

    const auto began = Clock::now();
    const fs::path directory(output);
    fs::create_directories(directory);
    const OutputLock lock(directory / ".lock");
    ae_model *loaded = nullptr;
    const auto load = packed_q8 ? ae_model_load_q8 : ae_model_load;
    require(load(checkpoint, &loaded));
    const std::unique_ptr<ae_model, decltype(&ae_model_free)> model(loaded, ae_model_free);
    const size_t dimension = ae_model_dimension(loaded);
    const auto policy = dimension == 224 ? xxs_policy : family_policy;
    json run_info = {{"policy", policy}, {"model_revision", ae_model_revision(loaded)},
                           {"checkpoint_path", fs::canonical(checkpoint).string()},
                           {"checkpoint_stamp", file_stamp(checkpoint)}, {"inputs", paths},
                           {"flags", flags}};
    if (packed_q8) run_info["weight_format"] = "packed-q8";
    const auto info = directory / "run.json";
    if (fs::exists(info)) {
        if (read_json(info) != run_info)
            throw std::runtime_error("resume requires the same manifest, checkpoint, kernel flags, and weight format");
    } else {
        write_json(info, run_info);
    }

    std::vector<Context> contexts;
    for (int i = 0; i < workers; ++i) {
        ae_context *context = nullptr;
        require(ae_context_create_with_flags(loaded, threads, flags, &context));
        contexts.emplace_back(context, ae_context_free);
    }
    Queue queue;
    std::atomic<size_t> indexed{0}, skipped{0}, failures{0};
    const auto failed = [&](size_t id, const std::exception &error) {
        ++failures;
        std::cerr << "track " << id << " failed: " << error.what() << '\n';
    };
    std::vector<std::thread> inference;
    inference.reserve(workers);
    const auto finish = [&] {
        queue.close();
        for (auto &thread : inference) thread.join();
    };
    const auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - began).count(); };
    try {
        for (const auto &context : contexts) {
            inference.emplace_back([&, worker = context.get()] {
                Track track{};
                while (queue.pop(track)) {
                    try {
                        const auto vector = pool(worker, dimension, track);
                        write_json(track.output, {{"id", track.id}, {"source", track.input_stamp},
                                                  {"duration_s", track.duration}, {"offsets_s", track.offsets},
                                                  {"embedding", vector}});
                        const auto done = ++indexed;
                        if (done % 25 == 0) std::cerr << done << " tracks embedded in " << elapsed() << " s\n";
                    } catch (const std::exception &error) {
                        failed(track.id, error);
                    }
                }
            });
        }

        for (size_t i = 0; i < paths.size(); ++i) {
            const auto destination = directory / (std::to_string(i) + ".json");
            try {
                auto stamp = file_stamp(paths[i]);
                if (fs::exists(destination)) {
                    try {
                        const auto previous = read_json(destination);
                        if (valid_previous(previous, i, stamp, dimension)) {
                            ++skipped;
                            continue;
                        }
                    } catch (const json::exception &) {
                        // A damaged result can be rebuilt from its source file.
                    }
                }
                queue.push(sample(i, destination, paths[i], std::move(stamp)));
            } catch (const std::exception &error) {
                failed(i, error);
            }
        }
    } catch (...) {
        finish();
        throw;
    }
    finish();
    std::cout << json({{"policy", policy}, {"paths", paths.size()}, {"indexed", indexed.load()},
                       {"resumed", skipped.load()}, {"failed", failures.load()}, {"seconds", elapsed()},
                       {"peak_rss_kib", peak_rss()}, {"workers", workers}, {"threads_per_worker", threads},
                       {"flags", flags}}).dump() << '\n';
    return failures ? 1 : 0;
}
}
