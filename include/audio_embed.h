#ifndef AUDIO_EMBED_H
#define AUDIO_EMBED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AE_API __attribute__((visibility("default")))

typedef struct ae_model ae_model;
typedef struct ae_context ae_context;

typedef enum ae_status {
    AE_OK = 0,
    AE_INVALID_ARGUMENT = 1,
    AE_MODEL_ERROR = 2,
    AE_RUNTIME_ERROR = 3,
    AE_OUT_OF_MEMORY = 4
} ae_status;

/* Valid on the calling thread until its next fallible API call. */
AE_API const char *ae_last_error(void);

/* Load mapped weights from an immutable file. Keep the file intact while any
 * context uses it. Freeing a model handle leaves its existing contexts usable. */
AE_API ae_status ae_model_load(const char *path, ae_model **out);
/* Pack the transformer's linear weights as Q8 on load. Requires the Arm
 * KleidiAI dot-product backend and uses the same float GGUF file. */
AE_API ae_status ae_model_load_q8(const char *path, ae_model **out);
/* Nonzero when the build has KleidiAI and the current CPU supports packed Q8. */
AE_API int ae_model_q8_available(void);
/* Pack the transformer, patch embedding, and pooling key/value projection. */
AE_API ae_status ae_model_load_q8_projections(const char *path, ae_model **out);
AE_API void ae_model_free(ae_model *model);
AE_API size_t ae_model_dimension(const ae_model *model);
/* Borrowed until the model handle is freed. Empty if the checkpoint omits it. */
AE_API const char *ae_model_revision(const ae_model *model);

typedef enum ae_context_flag {
    AE_REFERENCE_FRONTEND = 1,
    AE_FLASH_ATTENTION = 2,
    AE_FP16_MATMUL = 4,
    AE_FUSED_ROPE = 16, /* Fused axial rotation on the CPU backend. */
    AE_SIMD_FFT = 32,   /* Single-precision SIMD real FFT for log-mel features. */
    AE_FUSED_SWIGLU = 64,
    AE_ARM_DOT_ATTENTION = 128, /* Approximate self-attention with AE_FLASH_ATTENTION. */
    AE_FUSED_TRANSFORMER_BLOCK = 256 /* Direct K/V and scaled residual fusion with Arm attention. */
} ae_context_flag;

typedef struct ae_timing {
    double resample_s;
    double frontend_s;
    double graph_setup_s;
    double graph_execute_s;
} ae_timing;

/* Zero threads selects the default. Each context serializes its own calls at
 * the caller. Different contexts may run concurrently with shared weights. */
AE_API ae_status ae_context_create(const ae_model *model, int32_t threads, ae_context **out);
/* Flags are optional experiments. Zero selects sparse mel and F32 arithmetic. */
AE_API ae_status ae_context_create_with_flags(const ae_model *model, int32_t threads,
                                              uint32_t flags, ae_context **out);
AE_API ae_timing ae_context_last_timing(const ae_context *context);
AE_API void ae_context_free(ae_context *context);

/* Mono finite float PCM at 8–192 kHz, up to 30 seconds. On success writes
 * exactly the model dimension. Capacity is measured in floats. */
AE_API ae_status ae_encode_pcm(ae_context *context, const float *pcm, size_t samples,
                               uint32_t sample_rate, float *out, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
