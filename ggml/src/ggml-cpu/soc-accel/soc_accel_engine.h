#pragma once

// The v3 whole-model engine (INTERFACE.md section 11, #31 step 5): one job per token runs the whole model,
// so a llama_context in engine mode skips its graph. Reached from libllama, which does not link ggml-cpu's
// internals, through ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_soc_accel_engine").
// Plain C, no ggml headers.

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One of the model's tensors, as llama.cpp loaded it: host memory, contiguous, ggml type ids.
struct ggml_soc_accel_engine_tensor {
    const char * name;
    int          type;
    int64_t      ne[4];
    const void * data;
};

struct ggml_soc_accel_engine_api {
    // Builds the model image and takes the context whose memory is owner. 0, or -1 with *why set.
    int  (*load)(const void * owner, const struct ggml_soc_accel_engine_tensor * t, int n, uint32_t vocab, const char ** why);
    // SOC_ACCEL=validate: the caller also runs its graph and passes both logits to compare.
    bool (*validate)(void);
    // One token of seq at pos; out (vocab floats) may be NULL. 0, or -1 with *why set: the context cannot go on,
    // because its own KV cache was never filled.
    int  (*token)(int32_t seq, int32_t pos, int32_t token, float * out, const char ** why);
    void (*compare)(const float * engine, const float * cpu, uint32_t n);
    // The owner's sequence edits (llama_memory_*), so the engine's view of each sequence stays exact. seq -1: all.
    void (*seq_rm)(const void * owner, int32_t seq, int32_t p0, int32_t p1);
    void (*seq_cp)(const void * owner, int32_t src, int32_t dst, int32_t p0, int32_t p1);
    void (*seq_keep)(const void * owner, int32_t seq);
    void (*seq_forget)(const void * owner, int32_t seq); // positions moved (seq_add, seq_div): tokens unknown
    // A sequence's tokens, saved with and restored from llama's sequence state.
    uint32_t (*history)(int32_t seq, const int32_t ** tokens);
    void (*set_history)(int32_t seq, const int32_t * tokens, uint32_t n);
    // #119: token() in two halves. token_begin starts the token's job and returns while the engine runs (out is not
    // written yet); finish waits for it and writes out. Every other entry point finishes an outstanding job first.
    // On the model backend token_begin runs to completion.
    int  (*token_begin)(int32_t seq, int32_t pos, int32_t token, float * out, const char ** why);
    int  (*finish)(const char ** why);
    // #119: the logits destination of a token begun with out NULL: recorded while its job runs, or written now from
    // the engine's last logits if the job has already finished (no other job may have run since).
    void (*set_out)(float * out);
    // #119: the token just begun is a generated one: when its logits are read (finish), start the greedy argmax's job
    // at the next position (the next token_begin adopts it if it asks for that token, otherwise it is dropped).
    void (*allow_prefetch)(void);
};

const struct ggml_soc_accel_engine_api * ggml_soc_accel_get_engine_api(void);

#ifdef __cplusplus
}
#endif
