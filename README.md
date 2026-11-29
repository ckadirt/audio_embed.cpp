# audio_embed.cpp

A C++20 audio embedding prototype for the LAION CLAP2 family. It reads the
published float GGUFs, maps weights once, and produces normalized audio
vectors from mono PCM through a small C ABI. The CPU build covers Linux,
macOS, and Android arm64. Read the output width with `ae_model_dimension`.

| Model | Embedding dimensions | F16 checkpoint | F32 checkpoint |
| --- | ---: | ---: | ---: |
| CLAP2 XXS | 224 | 56 MB | 111 MB |
| CLAP2 XS | 320 | 98 MB | 195 MB |
| CLAP2 Small | 512 | 210 MB | 417 MB |
| CLAP2 Medium | 640 | 307 MB | 613 MB |
| CLAP2 Large | 960 | 682 MB | 1,362 MB |

[Checkpoint references and checksums](tests/variants.json) list the published
F16 and F32 assets by model size.

## Downloads

Open a successful [GitHub Actions run](https://github.com/ckadirt/audio_embed.cpp/actions/workflows/ci.yml)
to download the Linux, macOS, or Android arm64 artifact. Each archive contains
the CLI in `bin/`, the shared library in `lib/`, and the C header in
`include/`. Version tags beginning with `v` publish the same archives and
SHA-256 checksums to [GitHub Releases](https://github.com/ckadirt/audio_embed.cpp/releases).

Checkpoints are distributed separately through the upstream Hugging Face
repositories pinned in [the checkpoint manifest](tests/variants.json).

## Build

```sh
git submodule update --init
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Set `AE_BUILD_TOOLS=OFF` and `BUILD_TESTING=OFF` for a library-only build.
The API is in [include/audio_embed.h](include/audio_embed.h).

## Run and verify

```sh
mkdir -p weights
model_url=$(python3 -c 'import json; print(json.load(open("tests/golden.json"))["gguf_url"])')
curl -fLsS "$model_url" -o weights/clap2-xxs.gguf
build/aembed embed weights/clap2-xxs.gguf example.flac
build/aembed bench weights/clap2-xxs.gguf example.flac 12 4
build/ae_api_test weights/clap2-xxs.gguf
build/ae_tower_test weights/clap2-xxs.gguf tests/golden.json
python3 tests/verify.py build/aembed weights/clap2-xxs.gguf
python3 tests/check_index.py build/aembed weights/clap2-xxs.gguf
```

The benchmark loads the model and decodes one clip before warmup. Warm
latency includes resampling, feature extraction, and graph inference.
The CLI reports model load, decode, warmup, p50, p95, last-clip stage times,
and peak process RSS separately. `embed` and `bench` use the first
30 seconds at most.

The optional CPU flags form a bitmask. `1` uses the dense mel reference,
`2` enables fused attention, `4` uses FP16 weights directly for dense matmuls,
`16` fuses axial RoPE, and `32` uses the SIMD real FFT. The default uses
sparse mel and reference F32 graph arithmetic. Use `22` for fused attention, direct FP16 matmul, and fused axial
RoPE together. Flags `54` add the SIMD frontend. Flag `64` fuses the
SwiGLU activation, and flags `118` enable all of these optimizations. Flags `6` retain the
earlier fast graph for comparison.

Flag `128` selects the optional Arm dot-product self-attention kernel when
combined with flag `2`. Use `246` to combine it with the optimizations in
`118`. The kernel attends to every patch using int8 queries, keys, and
values, with a fused 16-bit softmax. On Android and Linux Arm64 it checks for
dot-product support at runtime. Other CPUs, short clips, and the CLAP2
pooling layer use ggml attention.

Flag `256` lets the Arm attention path read K/V directly in float32 and
fuses the transformer block's scaled residual updates. Combine it with
`246` as `502`. On CPUs without the Arm attention kernel, the original
graph path handles this flag combination.

[Golden metadata](tests/golden.json) pins the checkpoint, stock native revision,
and OpenCLIP reference. The fixtures are generated tones. To regenerate the
vectors, run `tests/make_goldens.py` in Python with OpenCLIP 4.2.2 and supply
the pinned stock `clap` executable, the GGUF, and the pinned OpenCLIP model
directory. Python serves the development tests and reference generation.
With the published F16 GGUFs in `weights/`, check all model sizes against the
stock CLI with:

```sh
python3 tests/verify_variants.py build/aembed /path/to/stock/clap weights
```

## Android

The optional `audio_embed-android-arm64-armv82` package uses the tiled
ggml CPU matmul kernel and optionally packs Q8 weights with KleidiAI. It
requires Armv8.2-A with FP16 vector arithmetic
and dot-product support. The Android arm64 package supports
the baseline Arm64 ISA and detects dot-product support at runtime.

```sh
ndk="$ANDROID_HOME/ndk/27.0.12077973"
cmake -S . -B build-android -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
cmake --build build-android --parallel
adb shell mkdir -p /data/local/tmp/aembed
adb push build-android/aembed build-android/libaudio_embed.so weights/clap2-xxs.gguf example.flac /data/local/tmp/aembed/
adb shell 'cd /data/local/tmp/aembed && LD_LIBRARY_PATH=. ./aembed bench clap2-xxs.gguf example.flac 12 4 22'
```

To build the Armv8.2-A package from the command line, add
`-DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+dotprod -DGGML_LLAMAFILE=ON -DGGML_CPU_KLEIDIAI=ON`
to the Android CMake command.

Run the generated-fixture parity suite on a connected device with
`python3 tests/android_smoke.py build-android weights/clap2-xxs.gguf`.

### Index a library

Create a NUL-separated manifest on the device and pass it to the native CLI.
Use a dedicated output directory. Each track yields one JSON record with its
sample offsets and pooled vector. A rerun using the same manifest, model,
kernel flags, and weight format reuses completed records whose source stamps and vectors pass
validation. Interrupting the process keeps completed rows available for resume.

```sh
adb shell 'cd /data/local/tmp/aembed &&
  find /sdcard/Music -type f \( -iname "*.flac" -o -iname "*.mp3" -o -iname "*.wav" -o -iname "*.m4a" \) -print0 > tracks.nul &&
  LD_LIBRARY_PATH=. ./aembed index clap2-xxs.gguf tracks.nul index 2 2 22'
```

Both Android Arm64 packages accept a trailing `q8` or `auto` on `embed`,
`bench`, or `index`. Packed Q8 requires Arm dot-product support. In `auto`
mode the CLI loads packed Q8 when it is available and float weights on other
CPUs. Q8 packing happens once at load and is shared between workers. Use the
same F16 or F32 GGUF. The C API exposes `ae_model_load_q8` and
`ae_model_q8_available` for applications that choose a mode at runtime.

```sh
LD_LIBRARY_PATH=lib bin/aembed index clap2-xxs.gguf tracks.nul index-auto 4 1 118 auto
```

Use `q8-projections` with `ae_model_load_q8_projections` to also pack the
patch embedding and the pooling key/value projection. `auto-projections`
uses the same kernel availability check as `auto`. The index records the
effective weight format when resuming. The CLI accepts up to eight indexing
workers. Each worker allocates its own reusable graph and scratch space.

```sh
LD_LIBRARY_PATH=lib bin/aembed index clap2-xxs.gguf tracks.nul index-fast 7 1 502 auto-projections
```

Use flags `50` for the SIMD frontend with float32 matmuls on a baseline
Arm64 build. The `auto` weight selection also works with these flags.

The indexer samples three 10-second excerpts at 10%, 50%, and 90% of the
available start interval, then L2-normalizes their mean. Songs of at most ten
seconds use one clip. A failed excerpt fails the track and leaves it eligible
for retry. The producer reads bounded excerpts through miniaudio for FLAC, MP3,
and WAV. On Android, other supported formats such as AAC in M4A use the
platform decoder. CPU contexts share one mapped checkpoint and a bounded queue
keeps decoding ahead of inference. The final JSON summary reports elapsed
wall time, exact distinct manifest paths, results written, reused records,
failures, and peak process RSS.
