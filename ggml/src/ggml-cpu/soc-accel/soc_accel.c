#include "soc_accel.h"

#include "ggml-impl.h"
#include "quants.h"
#include "soc_accel_regs.h"
#include "gemv_q8_0.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SOC_ACCEL_MAX_NE00 SOC_ACCEL_MAX_COLS
#define SOC_ACCEL_MAX_TENSORS 1024

static const char * const fallback_names[GGML_SOC_ACCEL_FB_COUNT] = {
    "not_q8_0", "src1_not_f32", "src1_not_contiguous", "ne00_too_wide", "not_packed", "backend_error",
};

// Counters are only touched by thread 0 of an op. shortcut: one graph computes at a time, add atomics if that changes.
static struct ggml_soc_accel_stats stats;
static struct { char name[GGML_MAX_NAME]; int64_t hits; } tensors[SOC_ACCEL_MAX_TENSORS];

static enum ggml_soc_accel_mode mode = GGML_SOC_ACCEL_ON;
static bool strict;
static bool device_available;
static const struct ggml_soc_accel_backend * backend;

static void cpu_gemv(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out) {
    for (int64_t r = 0; r < rows; r++) {
        ggml_vec_dot_q8_0_q8_0((int) ne00, out + r, 0, (const char *) w + r * w_stride, 0, act, 0, 1);
    }
}

static int model_gemv(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out) {
    uint8_t weight_record[SOC_ACCEL_MAX_RECORD_BYTES];
    uint8_t act_record[SOC_ACCEL_MAX_RECORD_BYTES];
    soc_gemv_pack_row((uint32_t) ne00, act, act_record);
    for (int64_t r = 0; r < rows; r++) {
        soc_gemv_pack_row((uint32_t) ne00, (const soc_q8_0_block *) ((const char *) w + r * w_stride), weight_record);
        out[r] = soc_gemv_row_hw((uint32_t) ne00, weight_record, act_record);
    }
    return 0;
}

static const struct ggml_soc_accel_backend backend_model  = { "model",  SOC_ACCEL_MAX_NE00, NULL,                model_gemv };
static const struct ggml_soc_accel_backend backend_device = { "device", SOC_ACCEL_MAX_COLS, soc_accel_dev_init, soc_accel_dev_gemv };

static int weight_order(const void * a, const void * b) {
    const struct ggml_tensor * x = *(const struct ggml_tensor * const *) a;
    const struct ggml_tensor * y = *(const struct ggml_tensor * const *) b;
    size_t xs = SOC_ACCEL_RECORD_BYTES(x->ne[0]) * x->ne[1];
    size_t ys = SOC_ACCEL_RECORD_BYTES(y->ne[0]) * y->ne[1];
    return xs < ys ? 1 : xs > ys ? -1 : strcmp(x->name, y->name);
}

void ggml_soc_accel_prepare(struct ggml_cgraph * graph) {
    if (mode == GGML_SOC_ACCEL_OFF || backend != &backend_device || !device_available) { return; }
    struct ggml_tensor ** weights = calloc(graph->n_nodes, sizeof(*weights));
    if (!weights) { return; }
    size_t n = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * op = graph->nodes[i];
        if (op->op == GGML_OP_MUL_MAT) {
            struct ggml_tensor * w = op->src[0];
            if (w->op != GGML_OP_NONE || w->type != GGML_TYPE_Q8_0 || !w->data || w->ne[0] <= 0 || w->ne[0] > SOC_ACCEL_MAX_COLS ||
                w->ne[0] % SOC_ACCEL_BLOCK || w->ne[1] <= 0 || w->ne[1] > SOC_ACCEL_MAX_ROWS || w->ne[2] != 1 || w->ne[3] != 1) { continue; }
            bool seen = false;
            for (size_t j = 0; j < n; j++) { if (weights[j]->data == w->data) { seen = true; break; } }
            if (!seen) { weights[n++] = w; }
        }
    }
    qsort(weights, n, sizeof(*weights), weight_order);
    for (size_t i = 0; i < n; i++) {
        struct ggml_tensor * w = weights[i];
        soc_accel_dev_prepare(w->data, w->nb[1], w->ne[1], w->ne[0]);
    }
    free(weights);
}

// stderr directly: the llama log callback may already be gone or muted at exit
static void print_stats(void) {
    if (mode == GGML_SOC_ACCEL_OFF) {
        return;
    }
    fprintf(stderr, "soc_accel: backend=%s jobs=%" PRId64 " rows=%" PRId64 " validated_rows=%" PRId64 " bad_rows=%" PRId64 "\n",
        backend->name, stats.jobs, stats.rows, stats.validated_rows, stats.bad_rows);
    for (int i = 0; i < GGML_SOC_ACCEL_FB_COUNT; i++) {
        if (stats.fallbacks[i]) {
            fprintf(stderr, "soc_accel: fallback %s: %" PRId64 "\n", fallback_names[i], stats.fallbacks[i]);
        }
    }
    for (int i = 0; i < SOC_ACCEL_MAX_TENSORS && tensors[i].hits; i++) {
        fprintf(stderr, "soc_accel: tensor %s: %" PRId64 "\n", tensors[i].name, tensors[i].hits);
    }
}

void ggml_soc_accel_init(void) {
    // called once from ggml_cpu_init, which holds the critical section
    const char * e = getenv("SOC_ACCEL");
    if (e && !strcmp(e, "off")) {
        mode = GGML_SOC_ACCEL_OFF;
    } else if (e && !strcmp(e, "validate")) {
        mode = GGML_SOC_ACCEL_VALIDATE;
    } else if (e && strcmp(e, "on")) {
        fprintf(stderr, "soc_accel: unknown SOC_ACCEL=%s, using on\n", e);
    }
    e = getenv("SOC_ACCEL_STRICT");
    strict = e && !strcmp(e, "1");

    e = getenv("SOC_ACCEL_BACKEND");
    backend = (e && !strcmp(e, "model")) ? &backend_model : &backend_device;
    if (e && strcmp(e, "device") && strcmp(e, "model")) {
        fprintf(stderr, "soc_accel: unknown SOC_ACCEL_BACKEND=%s, using device\n", e);
    }
    if (mode != GGML_SOC_ACCEL_OFF && backend->init && backend->init() != 0) {
        if (strict) {
            GGML_ABORT("soc_accel: backend %s unavailable (SOC_ACCEL_STRICT=1): %s", backend->name, soc_accel_dev_error());
        }
        fprintf(stderr, "soc_accel: backend %s unavailable, running on the CPU: %s\n", backend->name, soc_accel_dev_error());
        device_available = false;
    } else if (backend == &backend_device && mode != GGML_SOC_ACCEL_OFF) {
        device_available = true;
    }
    atexit(print_stats);
}

void ggml_soc_accel_set_mode(enum ggml_soc_accel_mode m) { mode = m; }
enum ggml_soc_accel_mode ggml_soc_accel_get_mode(void) { return mode; }
bool ggml_soc_accel_on_device(void) { return backend == &backend_device && device_available; }
bool ggml_soc_accel_on_model(void) { return backend == &backend_model; }
void ggml_soc_accel_set_backend(const struct ggml_soc_accel_backend * b) { backend = b ? b : &backend_model; }
void ggml_soc_accel_set_strict(bool s) { strict = s; }
void ggml_soc_accel_get_stats(struct ggml_soc_accel_stats * out) { *out = stats; }

int64_t ggml_soc_accel_tensor_hits(const char * name) {
    for (int i = 0; i < SOC_ACCEL_MAX_TENSORS && tensors[i].hits; i++) {
        if (!strcmp(tensors[i].name, name)) {
            return tensors[i].hits;
        }
    }
    return 0;
}

void ggml_soc_accel_reset_stats(void) {
    memset(&stats, 0, sizeof(stats));
    memset(tensors, 0, sizeof(tensors));
}

static const struct ggml_soc_accel_api api = {
    ggml_soc_accel_set_mode, ggml_soc_accel_set_backend, ggml_soc_accel_set_strict, ggml_soc_accel_get_stats,
    ggml_soc_accel_tensor_hits, ggml_soc_accel_reset_stats,
};
const struct ggml_soc_accel_api * ggml_soc_accel_get_api(void) { return &api; }

static void count_tensor(const char * name) {
    for (int i = 0; i < SOC_ACCEL_MAX_TENSORS; i++) {
        if (!tensors[i].hits) {
            snprintf(tensors[i].name, sizeof(tensors[i].name), "%s", name);
        }
        if (!strcmp(tensors[i].name, name)) {
            tensors[i].hits++;
            return;
        }
    }
    // table full: the hit is still in stats.jobs
}

static int check_rows(const float * got, const float * want, const void * weights, size_t stride,
                      const void * act, int64_t rows, uint32_t cols) {
    uint8_t weight_record[SOC_ACCEL_MAX_RECORD_BYTES];
    uint8_t act_record[SOC_ACCEL_MAX_RECORD_BYTES];
    soc_gemv_pack_row(cols, act, act_record);
    int bad = 0;
    for (int64_t r = 0; r < rows; r++) {
        soc_gemv_pack_row(cols, (const soc_q8_0_block *) ((const char *) weights + r * stride), weight_record);
        double abs_sum = soc_gemv_row_abs_sum(cols, weight_record, act_record);
        if (!soc_gemv_close(got[r], want[r], cols, abs_sum)) {
            bad++;
        }
    }
    return bad;
}

bool ggml_soc_accel_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    // use_ref marks the reference run of the backend tests: it must stay stock
    if (mode == GGML_SOC_ACCEL_OFF || params->use_ref) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const bool lead = params->ith == 0;

    int reason = -1;
    if (backend == &backend_device && !device_available) {
        reason = GGML_SOC_ACCEL_FB_BACKEND;
    } else if (src0->type != GGML_TYPE_Q8_0) {
        reason = GGML_SOC_ACCEL_FB_NOT_Q8_0;
    } else if (src1->type != GGML_TYPE_F32) {
        reason = GGML_SOC_ACCEL_FB_SRC1_TYPE;
    } else if (!ggml_is_contiguous(src1)) {
        reason = GGML_SOC_ACCEL_FB_SRC1_NONCONT;
    } else if (src0->ne[0] > backend->max_ne00) {
        reason = GGML_SOC_ACCEL_FB_TOO_WIDE;
    }
    if (reason >= 0) {
        if (lead) {
            stats.fallbacks[reason]++;
        }
        return false;
    }
    if (!lead) {
        return true; // the op's barrier in the graph loop covers thread 0's work
    }

    const int64_t ne00 = src0->ne[0], rows = src0->ne[1];
    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const size_t act_stride = ggml_row_size(GGML_TYPE_Q8_0, ne00);
    static float * ref;
    static int64_t ref_cap;
    if (mode == GGML_SOC_ACCEL_VALIDATE && ref_cap < rows) {
        ref = (float *) realloc(ref, rows * sizeof(float));
        GGML_ASSERT(ref);
        ref_cap = rows;
    }

    count_tensor(src0->name);
    for (int64_t i13 = 0; i13 < src1->ne[3]; i13++) {
        for (int64_t i12 = 0; i12 < src1->ne[2]; i12++) {
            const char * w = (const char *) src0->data + (i12 / r2) * src0->nb[2] + (i13 / r3) * src0->nb[3];
            const char * acts = (const char *) params->wdata + (i13 * src1->ne[2] + i12) * src1->ne[1] * act_stride;
            int batch = 0;
            if (backend == &backend_device) {
                float * out = (float *) ((char *) dst->data + i12 * dst->nb[2] + i13 * dst->nb[3]);
                batch = soc_accel_dev_batch(w, src0->nb[1], rows, ne00, acts, act_stride, out, dst->nb[1], (uint32_t) src1->ne[1]);
            }
            for (int64_t i11 = 0; i11 < src1->ne[1]; i11++) {
                const void * act = acts + i11 * act_stride;
                float * out = (float *) ((char *) dst->data + i11 * dst->nb[1] + i12 * dst->nb[2] + i13 * dst->nb[3]);

                const int job = backend == &backend_device ? batch : backend->gemv(w, src0->nb[1], rows, ne00, act, out);
                if (job != 0) {
                    if (job < 0 && strict) {
                        GGML_ABORT("soc_accel: %s backend job failed (SOC_ACCEL_STRICT=1)", backend->name);
                    }
                    // Other threads already left this op, so thread 0 finishes it on the CPU.
                    stats.fallbacks[job < 0 ? GGML_SOC_ACCEL_FB_BACKEND : GGML_SOC_ACCEL_FB_NOT_PACKED]++;
                    cpu_gemv(w, src0->nb[1], rows, ne00, act, out);
                } else {
                    stats.jobs++;
                    stats.rows += rows;
                    if (mode == GGML_SOC_ACCEL_VALIDATE) {
                        cpu_gemv(w, src0->nb[1], rows, ne00, act, ref);
                        stats.validated_rows += rows;
                        stats.bad_rows += check_rows(out, ref, w, src0->nb[1], act, rows, (uint32_t) ne00);
                    }
                }
            }
        }
    }
    return true;
}
