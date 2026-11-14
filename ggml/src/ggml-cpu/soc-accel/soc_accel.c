#include "soc_accel.h"

#include "ggml-impl.h"
#include "quants.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Largest ne00 the model needs (Qwen2.5-0.5B FFN down). Replaced by the interface limit when #9 lands.
#define SOC_ACCEL_MAX_NE00 4864
#define SOC_ACCEL_MAX_TENSORS 1024

// shortcut: placeholder tolerance, tighten to the Lab 2 limit when the golden model (#10) is the backend
#define SOC_ACCEL_TOL_REL 1e-4f
#define SOC_ACCEL_TOL_ABS 1e-5f

static const char * const fallback_names[GGML_SOC_ACCEL_FB_COUNT] = {
    "not_q8_0", "src1_not_f32", "src1_not_contiguous", "ne00_too_wide", "backend_error",
};

// Counters are only touched by thread 0 of an op. shortcut: one graph computes at a time, add atomics if that changes.
static struct ggml_soc_accel_stats stats;
static struct { char name[GGML_MAX_NAME]; int64_t hits; } tensors[SOC_ACCEL_MAX_TENSORS];

static enum ggml_soc_accel_mode mode = GGML_SOC_ACCEL_ON;
static bool strict;
static const struct ggml_soc_accel_backend * backend;

static void cpu_gemv(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out) {
    for (int64_t r = 0; r < rows; r++) {
        ggml_vec_dot_q8_0_q8_0((int) ne00, out + r, 0, (const char *) w + r * w_stride, 0, act, 0, 1);
    }
}

static int model_gemv(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out) {
    cpu_gemv(w, w_stride, rows, ne00, act, out); // becomes the golden GEMV model (#10)
    return 0;
}

static int device_init(void) {
    return -1; // stub: the /dev/soc_accel backend arrives with the driver (#64)
}

static int device_gemv(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out) {
    (void) w; (void) w_stride; (void) rows; (void) ne00; (void) act; (void) out;
    return -1;
}

static const struct ggml_soc_accel_backend backend_model  = { "model",  NULL,        model_gemv };
static const struct ggml_soc_accel_backend backend_device = { "device", device_init, device_gemv };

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
        GGML_LOG_WARN("soc_accel: unknown SOC_ACCEL=%s, using on\n", e);
    }
    e = getenv("SOC_ACCEL_STRICT");
    strict = e && !strcmp(e, "1");

    e = getenv("SOC_ACCEL_BACKEND");
    backend = (e && !strcmp(e, "device")) ? &backend_device : &backend_model;
    if (e && strcmp(e, "device") && strcmp(e, "model")) {
        GGML_LOG_WARN("soc_accel: unknown SOC_ACCEL_BACKEND=%s, using model\n", e);
    }
    if (mode != GGML_SOC_ACCEL_OFF && backend->init && backend->init() != 0) {
        if (strict) {
            GGML_ABORT("soc_accel: backend %s unavailable (SOC_ACCEL_STRICT=1)", backend->name);
        }
        GGML_LOG_WARN("soc_accel: backend %s unavailable, running on the CPU\n", backend->name);
        mode = GGML_SOC_ACCEL_OFF;
    }
    atexit(print_stats);
}

void ggml_soc_accel_set_mode(enum ggml_soc_accel_mode m) { mode = m; }
void ggml_soc_accel_set_backend(const struct ggml_soc_accel_backend * b) { backend = b ? b : &backend_model; }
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
    ggml_soc_accel_set_mode, ggml_soc_accel_set_backend, ggml_soc_accel_get_stats,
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

static int check_rows(const float * got, const float * want, int64_t rows) {
    int bad = 0;
    for (int64_t r = 0; r < rows; r++) {
        if (!(fabsf(got[r] - want[r]) <= SOC_ACCEL_TOL_REL * fabsf(want[r]) + SOC_ACCEL_TOL_ABS)) {
            bad++;
        }
    }
    return bad;
}

bool ggml_soc_accel_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (mode == GGML_SOC_ACCEL_OFF) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const bool lead = params->ith == 0;

    int reason = -1;
    if (src0->type != GGML_TYPE_Q8_0) {
        reason = GGML_SOC_ACCEL_FB_NOT_Q8_0;
    } else if (src1->type != GGML_TYPE_F32) {
        reason = GGML_SOC_ACCEL_FB_SRC1_TYPE;
    } else if (!ggml_is_contiguous(src1)) {
        reason = GGML_SOC_ACCEL_FB_SRC1_NONCONT;
    } else if (src0->ne[0] > SOC_ACCEL_MAX_NE00) {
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

    // The planner sized wdata for src1 quantized to Q8_0 (vec_dot_type), so one column always fits.
    void * act = params->wdata;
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
            for (int64_t i11 = 0; i11 < src1->ne[1]; i11++) {
                quantize_row_q8_0((const float *) ((const char *) src1->data + i11 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3]),
                                  act, ne00);
                float * out = (float *) ((char *) dst->data + i11 * dst->nb[1] + i12 * dst->nb[2] + i13 * dst->nb[3]);

                stats.jobs++;
                stats.rows += rows;
                if (backend->gemv(w, src0->nb[1], rows, ne00, act, out) != 0) {
                    if (strict) {
                        GGML_ABORT("soc_accel: %s backend job failed (SOC_ACCEL_STRICT=1)", backend->name);
                    }
                    // Other threads already left this op, so thread 0 finishes it on the CPU.
                    stats.fallbacks[GGML_SOC_ACCEL_FB_BACKEND]++;
                    cpu_gemv(w, src0->nb[1], rows, ne00, act, out);
                } else if (mode == GGML_SOC_ACCEL_VALIDATE) {
                    cpu_gemv(w, src0->nb[1], rows, ne00, act, ref);
                    stats.validated_rows += rows;
                    stats.bad_rows += check_rows(out, ref, rows);
                }
            }
        }
    }
    return true;
}
