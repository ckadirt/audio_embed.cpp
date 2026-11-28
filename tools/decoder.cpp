#include "decoder.h"

#include "miniaudio_config.h"

#ifdef __ANDROID__
#include "android_decoder.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ae::tools {
struct Decoder::State {
    explicit State(const std::string &path) {
        auto config = ma_decoder_config_init(ma_format_f32, 0, 0);
        open = ma_decoder_init_file(path.c_str(), &config, &decoder) == MA_SUCCESS;
        if (open) return;
#ifdef __ANDROID__
        android = std::make_unique<AndroidDecoder>(path);
#else
        throw std::runtime_error("cannot open audio decoder");
#endif
    }

    ~State() { if (open) ma_decoder_uninit(&decoder); }
#ifdef __ANDROID__
    std::unique_ptr<AndroidDecoder> android;
#endif
    bool open = false;
    ma_decoder decoder{};
    ma_uint64 frames = 0;
    ma_uint32 rate = 0;
    ma_uint32 channels = 0;
    ma_uint64 position = 0;
};

Decoder::Decoder(const std::string &path) : state(std::make_unique<State>(path)) {
    auto &s = *state;
    if (!s.open) return;
    if (ma_decoder_get_data_format(&s.decoder, nullptr, &s.channels, &s.rate, nullptr, 0) != MA_SUCCESS ||
        s.channels == 0 || s.channels > 32 || s.rate < 8000 || s.rate > 192000 ||
        ma_decoder_get_length_in_pcm_frames(&s.decoder, &s.frames) != MA_SUCCESS || s.frames == 0)
        throw std::runtime_error("cannot read seekable audio format or duration");
}

Decoder::~Decoder() = default;
double Decoder::duration() const {
#ifdef __ANDROID__
    if (state->android) return state->android->duration();
#endif
    return static_cast<double>(state->frames) / state->rate;
}

Clip Decoder::read(double start, double seconds) {
    auto &s = *state;
    if (!std::isfinite(start) || !std::isfinite(seconds) || start < 0 || start >= duration() ||
        seconds <= 0 || seconds > 30 || start * s.rate >= static_cast<double>(std::numeric_limits<int64_t>::max()))
        throw std::invalid_argument("invalid excerpt");
#ifdef __ANDROID__
    if (s.android) return s.android->read(start, seconds);
#endif
    const auto first = std::min<ma_uint64>(std::llround(start * s.rate), s.frames - 1);
    const auto count = std::min<ma_uint64>(std::max<int64_t>(1, std::llround(seconds * s.rate)), s.frames - first);
    if (first != s.position && ma_decoder_seek_to_pcm_frame(&s.decoder, first) != MA_SUCCESS)
        throw std::runtime_error("cannot seek audio");
    s.position = first;

    Clip clip{std::vector<float>(count), s.rate};
    constexpr ma_uint64 block_size = 4096;
    std::vector<float> interleaved(block_size * s.channels);
    for (ma_uint64 offset = 0; offset < count;) {
        ma_uint64 read = 0;
        const auto status = ma_decoder_read_pcm_frames(
            &s.decoder, interleaved.data(), std::min(block_size, count - offset), &read);
        if ((status != MA_SUCCESS && status != MA_AT_END) || !read)
            throw std::runtime_error("truncated or invalid audio");
        for (ma_uint64 frame = 0; frame < read; ++frame) {
            float sum = 0;
            for (ma_uint32 channel = 0; channel < s.channels; ++channel)
                sum += interleaved[frame * s.channels + channel];
            clip.pcm[offset + frame] = sum / static_cast<float>(s.channels);
        }
        offset += read;
        s.position += read;
    }
    return clip;
}
}
