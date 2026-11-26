/* GGUF to the engine's model (#81 Part B): reads every tensor of a llama.cpp GGUF file and packs an
 * soc_eng_model (weight records, fixed-point norm weights). Shared by test_engine and the HLS engine's
 * testbench; the HAL does the same from llama.cpp's loaded tensors. Plain C. */
#ifndef SOC_MODEL_GGUF_H
#define SOC_MODEL_GGUF_H

#include <stdint.h>

#include "engine.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char      name[96];
    uint32_t  type; /* ggml type: 0 F32, SOC_FMT_Q4_0, SOC_FMT_Q8_0 */
    uint64_t  ne[4];
    uint8_t * data; /* raw bytes, as in the file */
} soc_gguf_tensor;

/* Every tensor (at most max), data loaded; returns the count, or -1. Free with soc_gguf_free. */
int                     soc_gguf_load(const char * path, soc_gguf_tensor * out, int max);
void                    soc_gguf_free(soc_gguf_tensor * t, int n);
const soc_gguf_tensor * soc_gguf_find(const soc_gguf_tensor * t, int n, const char * name);
/* An F32 tensor's data, or NULL. */
const float *           soc_gguf_f32(const soc_gguf_tensor * t, int n, const char * name);
/* A ggml matrix (ne0 = cols, ne1 = rows) as weight records of its own format; malloc'd. */
uint8_t *               soc_gguf_pack_matrix(const soc_gguf_tensor * t);
/* The whole model; 0 on success. Frees with soc_eng_model_free. */
int                     soc_eng_model_from_gguf(const soc_gguf_tensor * t, int n, soc_eng_model * m);
void                    soc_eng_model_free(soc_eng_model * m);

#ifdef __cplusplus
}
#endif

#endif /* SOC_MODEL_GGUF_H */
