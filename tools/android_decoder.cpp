#include "android_decoder.h"

#include <media/NdkMediaCodec.h>
#include <media/NdkMediaExtractor.h>
#include <media/NdkMediaFormat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace ae::tools {
namespace {
using Format = std::unique_ptr<AMediaFormat, decltype(&AMediaFormat_delete)>;

void check(media_status_t status, const char *operation) {
    if (status != AMEDIA_OK) throw std::runtime_error(std::string(operation) + " failed");
}

struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
};

struct CodecDeleter {
    void operator()(AMediaCodec *codec) const {
        AMediaCodec_stop(codec);
        AMediaCodec_delete(codec);
    }
};

struct Output {
    AMediaCodec *codec;
    size_t index;
    ~Output() { AMediaCodec_releaseOutputBuffer(codec, index, false); }
};
}

struct AndroidDecoder::State {
    explicit State(const std::string &path)
        : extractor(AMediaExtractor_new(), AMediaExtractor_delete) {
        const File file{open(path.c_str(), O_RDONLY | O_CLOEXEC)};
        struct stat info {};
        if (!extractor || file.fd < 0 || fstat(file.fd, &info) != 0 || info.st_size <= 0)
            throw std::runtime_error("cannot open Android audio source");
        check(AMediaExtractor_setDataSourceFd(extractor.get(), file.fd, 0, info.st_size), "audio extractor");
        const auto tracks = AMediaExtractor_getTrackCount(extractor.get());
        for (size_t i = 0; i < tracks; ++i) {
            Format candidate(AMediaExtractor_getTrackFormat(extractor.get(), i), AMediaFormat_delete);
            const char *type = nullptr;
            if (candidate && AMediaFormat_getString(candidate.get(), AMEDIAFORMAT_KEY_MIME, &type) &&
                std::string_view(type).starts_with("audio/")) {
                if (!AMediaFormat_getInt64(candidate.get(), AMEDIAFORMAT_KEY_DURATION, &duration_us) ||
                    duration_us <= 0 || !AMediaFormat_getInt32(candidate.get(), AMEDIAFORMAT_KEY_SAMPLE_RATE, &rate) ||
                    rate < 8000 || rate > 192000)
                    continue;
                check(AMediaExtractor_selectTrack(extractor.get(), i), "audio track selection");
                format = std::move(candidate);
                mime = type;
                break;
            }
        }
        if (!format) throw std::runtime_error("no compatible Android audio track");
    }

    std::unique_ptr<AMediaExtractor, decltype(&AMediaExtractor_delete)> extractor;
    Format format{nullptr, AMediaFormat_delete};
    std::string mime;
    int64_t duration_us = 0;
    int32_t rate = 0;
};

AndroidDecoder::AndroidDecoder(const std::string &path) : state(std::make_unique<State>(path)) {}
AndroidDecoder::~AndroidDecoder() = default;
double AndroidDecoder::duration() const { return double(state->duration_us) / 1e6; }

Clip AndroidDecoder::read(double start, double seconds) {
    auto &s = *state;
    const auto start_us = std::llround(start * 1e6);
    const auto end_us = start_us + std::min<int64_t>(s.duration_us - start_us, std::llround(seconds * 1e6));
    check(AMediaExtractor_seekTo(s.extractor.get(), start_us, AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC),
          "audio seek");
    std::unique_ptr<AMediaCodec, CodecDeleter> codec(AMediaCodec_createDecoderByType(s.mime.c_str()));
    if (!codec) throw std::runtime_error("Android decoder unavailable for " + s.mime);
    check(AMediaCodec_configure(codec.get(), s.format.get(), nullptr, nullptr, 0), "audio codec configuration");
    check(AMediaCodec_start(codec.get()), "audio codec startup");

    Clip clip{{}, static_cast<uint32_t>(s.rate)};
    const size_t wanted = std::max<int64_t>(1, std::llround((end_us - start_us) * s.rate / 1e6));
    clip.pcm.reserve(wanted);
    int32_t channels = 0, encoding = 2;
    bool input_done = false, output_done = false;
    using Clock = std::chrono::steady_clock;
    auto last_progress = Clock::now();
    while (!output_done && clip.pcm.size() < wanted) {
        bool progressed = false;
        if (!input_done) {
            const auto index = AMediaCodec_dequeueInputBuffer(codec.get(), 1000);
            if (index >= 0) {
                size_t capacity = 0;
                auto *buffer = AMediaCodec_getInputBuffer(codec.get(), index, &capacity);
                if (!buffer) throw std::runtime_error("missing audio input buffer");
                const auto pts = AMediaExtractor_getSampleTime(s.extractor.get());
                const auto bytes = AMediaExtractor_readSampleData(s.extractor.get(), buffer, capacity);
                input_done = bytes < 0 || pts < 0;
                if (!input_done && static_cast<size_t>(bytes) > capacity)
                    throw std::runtime_error("audio sample exceeds codec input capacity");
                check(AMediaCodec_queueInputBuffer(codec.get(), index, 0, input_done ? 0 : bytes,
                          input_done ? 0 : pts, input_done ? AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM : 0),
                      "audio codec input");
                if (!input_done) AMediaExtractor_advance(s.extractor.get());
                progressed = true;
            }
        }

        AMediaCodecBufferInfo info{};
        const auto index = AMediaCodec_dequeueOutputBuffer(codec.get(), &info, 2000);
        if (index == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED) {
            Format format(AMediaCodec_getOutputFormat(codec.get()), AMediaFormat_delete);
            int32_t rate = 0;
            if (!format || !AMediaFormat_getInt32(format.get(), AMEDIAFORMAT_KEY_CHANNEL_COUNT, &channels) ||
                channels < 1 || channels > 32 ||
                !AMediaFormat_getInt32(format.get(), AMEDIAFORMAT_KEY_SAMPLE_RATE, &rate) || rate != s.rate)
                throw std::runtime_error("unsupported decoded audio layout");
            AMediaFormat_getInt32(format.get(), "pcm-encoding", &encoding);
            if (encoding != 2 && encoding != 4) throw std::runtime_error("unsupported Android PCM type");
            progressed = true;
        } else if (index >= 0) {
            const Output guard{codec.get(), static_cast<size_t>(index)};
            output_done = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
            if (info.size > 0 && !(info.flags & AMEDIACODEC_BUFFER_FLAG_CODEC_CONFIG)) {
                size_t capacity = 0;
                const auto *buffer = AMediaCodec_getOutputBuffer(codec.get(), index, &capacity);
                if (!buffer || !channels || info.offset < 0 ||
                    static_cast<size_t>(info.offset) > capacity ||
                    static_cast<size_t>(info.size) > capacity - static_cast<size_t>(info.offset))
                    throw std::runtime_error("invalid Android PCM buffer");
                const size_t sample_bytes = encoding == 2 ? sizeof(int16_t) : sizeof(float);
                const size_t frame_bytes = sample_bytes * channels;
                const size_t frames = info.size / frame_bytes;
                const auto before_start = (double(start_us) - double(info.presentationTimeUs)) * s.rate / 1e6;
                const size_t skip = size_t(std::clamp(std::ceil(before_start), 0.0, double(frames)));
                for (size_t frame = skip; frame < frames && clip.pcm.size() < wanted; ++frame) {
                    float sum = 0;
                    for (int32_t channel = 0; channel < channels; ++channel) {
                        const auto *sample = buffer + info.offset + frame * frame_bytes + channel * sample_bytes;
                        if (encoding == 2) {
                            int16_t value;
                            std::memcpy(&value, sample, sizeof(value));
                            sum += value / 32768.f;
                        } else {
                            float value;
                            std::memcpy(&value, sample, sizeof(value));
                            sum += value;
                        }
                    }
                    clip.pcm.push_back(sum / channels);
                }
            }
            progressed = true;
        } else if (index != AMEDIACODEC_INFO_TRY_AGAIN_LATER && index != AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED) {
            throw std::runtime_error("Android audio decoder failed");
        }

        if (progressed) last_progress = Clock::now();
        else if (Clock::now() - last_progress > std::chrono::seconds(5))
            throw std::runtime_error("Android audio decoder timed out");
    }
    if (clip.pcm.empty() || (end_us < s.duration_us && clip.pcm.size() != wanted))
        throw std::runtime_error("Android decoder returned an incomplete excerpt");
    return clip;
}
}
