#include "audio_embed.h"

#include <math.h>
#include <stdio.h>

#define CHECK(condition) do { \
    if (!(condition)) { fprintf(stderr, "%s failed on line %d\n", #condition, __LINE__); return 1; } \
} while (0)

int main(int argc, char **argv) {
    ae_model *model = NULL;
    ae_context *context = NULL;
    float output = 17;
    CHECK(ae_model_load(NULL, &model) == AE_INVALID_ARGUMENT && model == NULL);
    CHECK(ae_last_error()[0] != '\0');
    CHECK(ae_model_load_q8(NULL, &model) == AE_INVALID_ARGUMENT && model == NULL);
    CHECK(ae_model_load("/audio-embed-missing-test-model", &model) == AE_MODEL_ERROR && model == NULL);
    CHECK(ae_context_create(NULL, 1, &context) == AE_INVALID_ARGUMENT && context == NULL);
    CHECK(ae_encode_pcm(NULL, &output, 1, 32000, &output, 1) == AE_INVALID_ARGUMENT && output == 17);
    CHECK(ae_model_dimension(NULL) == 0);
    ae_context_free(NULL);
    ae_model_free(NULL);
    if (argc > 1) {
        float vector[225];
        vector[0] = 17;
        vector[224] = 19;
        const float pcm = .4f, bad_sample = NAN;
        CHECK(ae_model_load(argv[1], &model) == AE_OK);
        CHECK(ae_model_dimension(model) == 224);
        CHECK(ae_context_create_with_flags(model, 2, 8, &context) == AE_INVALID_ARGUMENT);
        CHECK(context == NULL);
        CHECK(ae_context_create(model, 2, &context) == AE_OK);
        ae_model_free(model);
        CHECK(ae_encode_pcm(context, &pcm, 1, 32000, vector, 223) == AE_INVALID_ARGUMENT);
        CHECK(ae_encode_pcm(context, &bad_sample, 1, 32000, vector, 225) == AE_INVALID_ARGUMENT);
        CHECK(ae_encode_pcm(context, &pcm, 1, 0, vector, 225) == AE_INVALID_ARGUMENT);
        CHECK(vector[0] == 17 && vector[224] == 19);
        CHECK(ae_encode_pcm(context, &pcm, 1, 32000, vector, 225) == AE_OK);
        CHECK(ae_last_error()[0] == '\0' && vector[224] == 19);
        double norm = 0;
        for (size_t i = 0; i < 224; ++i) norm += (double) vector[i] * vector[i];
        CHECK(norm > .99999 && norm < 1.00001);
        ae_context_free(context);
    }
    return 0;
}
