#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <time.h>
static int fake_clock(clockid_t id, struct timespec * ts);
#define clock_gettime fake_clock
#include "../ggml/src/ggml-cpu/soc-accel/soc_accel_driver.c"
#undef clock_gettime
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include "gguf.h"
static int calls;
static int complete;
static int emulate;
static int preempt; /* the job finishes while the poller is descheduled past its deadline */
static const int32_t * token_logits;
static void * address(uint32_t bus) {
    for (unsigned i = 0; i < n_buffers; i++) {
        if (bus >= buffers[i].bus && (uint64_t) bus < (uint64_t) buffers[i].bus + buffers[i].size) {
            return buffers[i].cpu + bus - buffers[i].bus;
        }
    }
    assert(0);
    return NULL;
}
/* A token job's logits (X32, INTERFACE.md 11.8): 34.0000019 and -2.5 first, then values well past 2^24. */
static int32_t fake_logit(uint32_t i) {
    return i == 0 ? 17825793 : i == 1 ? -1310720 : (int32_t) (i * 2654435761u);
}
static int fake_clock(clockid_t id, struct timespec * ts) {
    (void) id;
    ts->tv_sec = 0;
    ts->tv_nsec = calls++ * 1000000;
    if (preempt && calls > 1) {
        /* Woken 10 s later: far past any job timeout, and the job finished while the thread slept. */
        ts->tv_sec = 10;
        regs[SOC_ACCEL_AP_CTRL / 4] = SOC_ACCEL_AP_IDLE;
        return 0;
    }
    if (complete && calls > 1) {
        if (emulate && rd(SOC_ACCEL_AP_CTRL) == SOC_ACCEL_AP_START && rd(SOC_ACCEL_FLAGS) == SOC_V3_FLAG_TOKEN) {
            int32_t * v = address(rd(SOC_ACCEL_RES_ADDR));
            for (uint32_t i = 0; i < eng_vocab; i++) { v[i] = token_logits ? token_logits[i] : fake_logit(i); }
        } else if (emulate && rd(SOC_ACCEL_AP_CTRL) == SOC_ACCEL_AP_START) {
            soc_gemv_hw_job(rd(SOC_ACCEL_ROWS), rd(SOC_ACCEL_COLS), rd(SOC_ACCEL_VECS), address(rd(SOC_ACCEL_W_ADDR)),
                            address(rd(SOC_ACCEL_ACT_ADDR)), address(rd(SOC_ACCEL_RES_ADDR)));
        }
        regs[SOC_ACCEL_AP_CTRL / 4] = SOC_ACCEL_AP_IDLE;
    }
    return 0;
}
static void round_trip_file(const char * path) {
    struct gguf_init_params params = { .no_alloc = true, .ctx = NULL };
    struct gguf_context * model = gguf_init_from_file(path, params);
    assert(model);
    FILE * file = fopen(path, "rb");
    assert(file);
    size_t tensors = 0, rows = 0;
    for (int64_t t = 0; t < gguf_get_n_tensors(model); t++) {
        if (gguf_get_tensor_type(model, t) != GGML_TYPE_Q8_0) { continue; }
        const int64_t * ne = gguf_get_tensor_ne(model, t);
        assert(ne[0] > 0 && ne[0] <= SOC_ACCEL_MAX_COLS && ne[0] % 32 == 0);
        size_t source_bytes = (size_t) ne[0] / 32 * 34;
        soc_q8_0_block * source = malloc(source_bytes), * restored = malloc(source_bytes);
        unsigned char * record = malloc(SOC_ACCEL_RECORD_BYTES(ne[0]));
        assert(source && restored && record);
        assert(fseeko(file, (off_t) (gguf_get_data_offset(model) + gguf_get_tensor_offset(model, t)), SEEK_SET) == 0);
        for (int64_t r = 0; r < ne[1] * ne[2] * ne[3]; r++) {
            assert(fread(source, 1, source_bytes, file) == source_bytes);
            soc_gemv_pack_row(ne[0], source, record);
            soc_gemv_unpack_row(ne[0], record, restored);
            assert(memcmp(source, restored, source_bytes) == 0);
            rows++;
        }
        free(source); free(restored); free(record);
        tensors++;
    }
    assert(tensors > 0);
    printf("round trip: %s: %zu Q8_0 tensors, %zu rows PASS\n", path, tensors, rows);
    fclose(file);
    gguf_free(model);
}
int main(int argc, char ** argv) {
    uint32_t memory[SOC_ACCEL_MAP_SIZE / 4] = {0};
    regs = memory;
    complete = 1;
    assert(submit(4, 32, 0x1000, 0x2000, 0x3000) == 0);
    assert(memory[SOC_ACCEL_ROWS / 4] == 4);
    assert(memory[SOC_ACCEL_W_ADDR / 4] == 0x1000);
    assert(memory[SOC_ACCEL_FLAGS / 4] == 0);
    for (uint32_t error = 1; error <= SOC_ACCEL_ERR_VECS; error++) {
        failed = false;
        calls = 0;
        memory[SOC_ACCEL_AP_RETURN / 4] = error;
        assert(submit(4, 32, 0x1000, 0x2000, 0x3000) == -1);
        assert(failed);
        memory[SOC_ACCEL_ROWS / 4] = 99;
        assert(submit(4, 32, 0x1000, 0x2000, 0x3000) == -1);
        assert(memory[SOC_ACCEL_ROWS / 4] == 99);
    }
    failed = false;
    calls = 0;
    complete = 0;
    memory[SOC_ACCEL_AP_RETURN / 4] = SOC_ACCEL_OK;
    assert(submit(4, 32, 0x1000, 0x2000, 0x3000) == -1);
    assert(failed);
    /* A job that finished while the poller was descheduled past its deadline is not a timeout. */
    failed = false;
    calls = 0;
    preempt = 1;
    const uint64_t timeouts_before = timeouts;
    memory[SOC_ACCEL_AP_CTRL / 4] = SOC_ACCEL_AP_START;
    assert(submit(4, 32, 0x1000, 0x2000, 0x3000) == 0);
    assert(!failed && timeouts == timeouts_before);
    preempt = 0;
    failed = false;
    complete = 1;
    memory[SOC_ACCEL_AP_CTRL / 4] = SOC_ACCEL_AP_IDLE;
    emulate = 1;
    max_vecs = 8;
    fd = 12345;
    n_buffers = 4;
    buffers[0] = (struct buffer) { calloc(1, SOC_ACCEL_ACT_BYTES), 0x100000, SOC_ACCEL_ACT_BYTES, 0 };
    buffers[1] = (struct buffer) { calloc(1, SOC_ACCEL_IO_BYTES), 0x300000, SOC_ACCEL_IO_BYTES, 0 };
    buffers[2] = (struct buffer) { calloc(1, 96), 0x600000, 96, 0 };
    buffers[3] = (struct buffer) { calloc(1, 96), 0x700000, 96, 0 };
    _Alignas(64) soc_q8_0_block weights[3] = {0};
    soc_q8_0_block activations[3] = {0}, unpacked[3] = {0};
    for (int i = 0; i < 3; i++) {
        weights[i].d = activations[i].d = 0x3c00;
        for (int j = 0; j < 32; j++) { weights[i].qs[j] = i + 1; activations[i].qs[j] = i + 2; }
    }
    assert(soc_accel_dev_prepare(weights, 34, 3, 32) == 0);
    size_t used = buffers[2].used;
    assert(soc_accel_dev_prepare(weights, 34, 3, 32) == 0 && buffers[2].used == used);
    for (struct piece * p = pieces; p; p = p->next) {
        size_t row = ((const soc_q8_0_block *) p->source - weights);
        for (int64_t i = 0; i < p->rows; i++) {
            soc_gemv_unpack_row(32, p->buffer->cpu + p->offset + i * SOC_ACCEL_RECORD_BYTES(32), &unpacked[row + i]);
        }
    }
    assert(memcmp(weights, unpacked, sizeof(weights)) == 0);
    float output[9];
    calls = 0;
    assert(soc_accel_dev_batch(weights, 34, 3, 32, activations, 34, output, 3 * sizeof(float), 3) == 0);
    assert(rd(SOC_ACCEL_VECS) == 3);
    for (int v = 0; v < 3; v++) {
        for (int r = 0; r < 3; r++) { assert(output[v * 3 + r] == 32 * (r + 1) * (v + 2)); }
    }
    float view[4] = {-99, -99, -99, -99};
    calls = 0;
    assert(soc_accel_dev_batch(weights, 34, 1, 32, activations, 34, view, 2 * sizeof(float), 2) == 0);
    assert(view[0] == 64 && view[2] == 96 && view[1] == -99 && view[3] == -99);
    soc_q8_0_block many_activations[9];
    float many_outputs[27];
    for (int v = 0; v < 9; v++) {
        many_activations[v].d = 0x3c00;
        memset(many_activations[v].qs, v + 2, sizeof(many_activations[v].qs));
    }
    calls = 0;
    timing = true;
    assert(soc_accel_dev_batch(weights, 34, 3, 32, many_activations, 34, many_outputs, 3 * sizeof(float), 9) == 0);
    timing = false;
    assert(rd(SOC_ACCEL_VECS) == 1);
    for (int v = 0; v < 9; v++) {
        for (int r = 0; r < 3; r++) { assert(many_outputs[v * 3 + r] == 32 * (r + 1) * (v + 2)); }
    }
    assert(t_ticks[T_TOTAL] > 0 && t_ticks[T_POLL] > 0 && t_ticks[T_TOTAL] >= t_ticks[T_POLL]);
    for (unsigned i = FIRST_WEIGHT; i < n_buffers; i++) { buffers[i].used = buffers[i].size; }
    soc_q8_0_block bad_scale = weights[0];
    bad_scale.d = 0x7c00;
    assert(soc_accel_dev_prepare(&bad_scale, 34, 1, 32) == -1);
    assert(n_rejected == 1 && skipped_tensors == 1);
    soc_q8_0_block bad_activations[3] = { activations[0], activations[1], activations[2] };
    bad_activations[1].d = 0x7e00;
    calls = 0;
    assert(soc_accel_dev_batch(weights, 34, 3, 32, bad_activations, 34, output, 3 * sizeof(float), 3) == 1);
    weight_limit = 0;
    soc_q8_0_block skipped = weights[0];
    assert(soc_accel_dev_prepare(&skipped, 34, 1, 32) == -1);
    assert(n_rejected == 2);
    assert(soc_accel_dev_batch(&skipped, 34, 1, 32, activations, 34, output, sizeof(float), 1) == 1);
    calls = 0;
    assert(soc_accel_dev_batch(weights, 34, 3, 32, activations, 34, output, 3 * sizeof(float), 3) == 0);
    ggml_backend_cpu_set_invalidation_callback(invalidate);
    ggml_backend_buffer_t source_buffer = ggml_backend_cpu_buffer_from_ptr(weights, sizeof(weights));
    ggml_backend_buffer_free(source_buffer);
    ggml_backend_cpu_set_invalidation_callback(NULL);
    assert(pieces == NULL && buffers[2].used == 0);
    assert(buffers[3].used == 0);
    for (unsigned i = 0; i < n_buffers; i++) { free(buffers[i].cpu); }
    const uint32_t large_rows = 600000;
    soc_q8_0_block * large_weights = malloc(large_rows * sizeof(*large_weights));
    float * large_output = malloc(large_rows * sizeof(*large_output));
    assert(large_weights && large_output);
    for (uint32_t r = 0; r < large_rows; r++) { large_weights[r] = weights[0]; }
    n_buffers = 3;
    buffers[0] = (struct buffer) { calloc(1, SOC_ACCEL_ACT_BYTES), 0x100000, SOC_ACCEL_ACT_BYTES, 0 };
    buffers[1] = (struct buffer) { calloc(1, SOC_ACCEL_IO_BYTES), 0x300000, SOC_ACCEL_IO_BYTES, 0 };
    size_t large_bytes = (size_t) large_rows * SOC_ACCEL_RECORD_BYTES(32);
    buffers[2] = (struct buffer) { calloc(1, large_bytes), 0x600000, large_bytes, 0 };
    assert(buffers[0].cpu && buffers[1].cpu && buffers[2].cpu);
    calls = 0;
    assert(soc_accel_dev_prepare(large_weights, 34, large_rows, 32) == 0);
    uint64_t before_jobs = jobs;
    calls = 0;
    assert(soc_accel_dev_batch(large_weights, 34, large_rows, 32, activations, 34, large_output, 0, 1) == 0);
    assert(jobs - before_jobs == 2);
    for (uint32_t r = 0; r < large_rows; r++) { assert(large_output[r] == 64); }
    invalidate(large_weights, large_rows * sizeof(*large_weights));
    free(large_weights); free(large_output);
    free(buffers[0].cpu); free(buffers[1].cpu); free(buffers[2].cpu);
    /* v3 token job (INTERFACE.md 11.5): its registers, the logits to F32 with one rounding, an engine error. */
    n_buffers = 3;
    buffers[0] = (struct buffer) { calloc(1, 4096), 0x100000, 4096, 0 };
    buffers[1] = (struct buffer) { calloc(1, SOC_V3_KV_BYTES), 0x200000, SOC_V3_KV_BYTES, 0 };
    buffers[2] = (struct buffer) { calloc(1, SOC_V3_LOGITS_BYTES), 0x800000, SOC_V3_LOGITS_BYTES, 0 };
    eng_image = &buffers[0], eng_kv = &buffers[1], eng_logits = &buffers[2];
    eng_bytes = 4096, eng_layers = 3, eng_vocab = SOC_V3_VOCAB;
    static float logits[SOC_V3_VOCAB];
    failed = false;
    memory[SOC_ACCEL_AP_RETURN / 4] = SOC_ACCEL_OK;
    calls = 0;
    assert(soc_accel_dev_engine_token(17, 5, logits) == 0 && eng_jobs == 1);
    assert(rd(SOC_ACCEL_ROWS) == 17 && rd(SOC_ACCEL_COLS) == 5 && rd(SOC_ACCEL_VECS) == 1 && rd(SOC_ACCEL_FLAGS) == SOC_V3_FLAG_TOKEN);
    assert(rd(SOC_ACCEL_W_ADDR) == 0x100000 && rd(SOC_ACCEL_ACT_ADDR) == 0x200000 && rd(SOC_ACCEL_RES_ADDR) == 0x800000);
    assert(logits[0] == 34.0f && logits[1] == -2.5f);
    for (uint32_t i = 0; i < SOC_V3_VOCAB; i++) {
        const float want = soc_v3_logit_to_f32(fake_logit(i));
        assert(memcmp(&logits[i], &want, sizeof(want)) == 0);
    }
    logits[0] = -1;
    calls = 0;
    assert(soc_accel_dev_engine_token(18, 6, NULL) == 0 && eng_jobs == 2 && logits[0] == -1); /* no output: no conversion */

    int32_t greedy;
    int32_t cases[] = { INT32_MIN, -12, 17825792, 12, 17825793, 20, -55, -7, 17825793 };
    eng_vocab = sizeof(cases) / sizeof(cases[0]);
    token_logits = cases;
    for (int pass = 0; pass < 2; pass++) {
        calls = 0;
        assert(soc_accel_dev_engine_token_start(19, 7, logits) == 0);
        assert(soc_accel_dev_engine_token_finish(&greedy) == 0);
        assert(greedy == (pass == 0 ? 2 : 8));
        for (uint32_t i = 0; i < eng_vocab; i++) {
            const float want = soc_v3_logit_to_f32(cases[i]);
            assert(memcmp(&logits[i], &want, sizeof(want)) == 0);
        }
        cases[8] = INT32_MAX;
    }
    assert(soc_accel_dev_engine_token_finish(&greedy) == 0 && greedy == -1);
    memory[SOC_ACCEL_AP_RETURN / 4] = SOC_ACCEL_ERR_MODEL;
    calls = 0;
    assert(soc_accel_dev_engine_token(1, 0, logits) == -1 && failed && eng_jobs == 4);
    assert(soc_accel_dev_engine_token(1, 0, logits) == -1); /* the device stays disabled */
    for (unsigned i = 0; i < 3; i++) { free(buffers[i].cpu); }
    puts("driver polling: success, hardware error, timeout, finished while descheduled PASS");
    puts("v3 token job: registers, X32 logits to F32 (one rounding), no-output job, engine error disables PASS");
    puts("arena round trip, reuse, split buffers, vector batches, row splits, partial offload, buffer lifetime invalidation PASS");
    for (int i = 1; i < argc; i++) { round_trip_file(argv[i]); }
    return 0;
}
