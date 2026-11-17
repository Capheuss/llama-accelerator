// Host test for the SoC accelerator HAL (GGML_SOC_ACCEL, model backend): mul_mat through the HAL against the
// stock path, for every Q8_0 weight shape of Qwen2.5-0.5B, at 1 and 4 threads, with several activation columns.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "soc_accel.h"
#include "gemv_q8_0.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

static int n_failed = 0;

#define CHECK(cond, ...) do { if (!(cond)) { n_failed++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

struct shape { const char * name; int64_t ne00, rows; };

// hidden 896, KV 128, FFN 4864, vocab 151936
static const shape shapes[] = {
    {"attn_q.weight", 896, 896}, {"attn_k.weight", 896, 128}, {"ffn_gate.weight", 896, 4864},
    {"ffn_down.weight", 4864, 896}, {"output.weight", 896, 151936},
};

static const ggml_soc_accel_api * api;

static int corrupt_calls;
static int corrupting_gemv(const void * w, size_t ws, int64_t rows, int64_t ne00, const void * act, float * out) {
    (void) w; (void) ws; (void) ne00; (void) act;
    corrupt_calls++;
    for (int64_t r = 0; r < rows; r++) out[r] = 1e6f;
    return 0;
}
static int failing_gemv(const void * w, size_t ws, int64_t rows, int64_t ne00, const void * act, float * out) {
    (void) w; (void) ws; (void) rows; (void) ne00; (void) act; (void) out;
    return -1;
}
static const ggml_soc_accel_backend backend_corrupt = { "corrupt", 4864, NULL, corrupting_gemv };
static const ggml_soc_accel_backend backend_fail    = { "fail",    4864, NULL, failing_gemv };
static int missing_gemv(const void * w, size_t ws, int64_t rows, int64_t ne00, const void * act, float * out) {
    (void) w; (void) ws; (void) rows; (void) ne00; (void) act; (void) out;
    return 1;
}
static const ggml_soc_accel_backend backend_miss    = { "miss",    4864, NULL, missing_gemv };
static int near_gemv(const void * w, size_t ws, int64_t rows, int64_t ne00, const void * act, float * out) {
    auto dot = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->vec_dot;
    for (int64_t r = 0; r < rows; r++) {
        dot((int) ne00, out + r, 0, (const char *) w + r * ws, 0, act, 0, 1);
        out[r] *= 1.00005f;
    }
    return 0;
}
static const ggml_soc_accel_backend backend_near = { "near", 4864, NULL, near_gemv };

static std::vector<float> run(ggml_backend_t be, const shape & s, ggml_type wtype, int64_t cols, int nth,
                              ggml_soc_accel_mode mode, const ggml_soc_accel_backend * b = NULL, bool aligned = false) {
    api->set_mode(mode);
    api->set_backend(b);
    api->reset_stats();

    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, wtype, s.ne00, s.rows);
    ggml_set_name(w, s.name);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.ne00, cols);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    srand(1); // same data for every call
    std::vector<float> wf(s.ne00 * s.rows), xf(s.ne00 * cols);
    for (auto & v : wf) v = (float) rand() / RAND_MAX - 0.5f;
    for (auto & v : xf) v = ((float) rand() / RAND_MAX - 0.5f) * 5.0f;
    if (aligned) {
        for (auto & v : wf) v = 1.0f;
        for (auto & v : xf) v = 1.0f;
    }
    std::vector<char> wq(ggml_nbytes(w));
    ggml_quantize_chunk(wtype, wf.data(), wq.data(), 0, s.rows, s.ne00, NULL);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto set_threads = (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    set_threads(be, nth);
    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute failed");

    std::vector<float> out(s.rows * cols);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    if (wtype == GGML_TYPE_Q8_0 && mode == GGML_SOC_ACCEL_ON && b == NULL) {
        std::vector<soc_q8_0_block> aq(s.ne00 / 32);
        std::vector<uint8_t> ar(SOC_ACCEL_RECORD_BYTES(s.ne00)), wr(ar.size());
        int bad = 0;
        for (int64_t v = 0; v < cols; v++) {
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(xf.data() + v * s.ne00, aq.data(), s.ne00);
            soc_gemv_pack_row(s.ne00, aq.data(), ar.data());
            for (int64_t r = 0; r < s.rows; r++) {
                soc_gemv_pack_row(s.ne00, (const soc_q8_0_block *) (wq.data() + r * ggml_row_size(wtype, s.ne00)), wr.data());
                float want = soc_gemv_row_hw(s.ne00, wr.data(), ar.data());
                if (memcmp(&out[v * s.rows + r], &want, sizeof(float))) { bad++; }
            }
        }
        CHECK(bad == 0, "%s model is not bit-exact against golden: %d rows", s.name, bad);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static void expect_close(const std::vector<float> & a, const std::vector<float> & b, const char * what) {
    int bad = 0;
    for (size_t i = 0; i < a.size(); i++) {
        if (!(fabsf(a[i] - b[i]) <= 1e-4f * fabsf(b[i]) + 1e-5f)) bad++;
    }
    CHECK(bad == 0, "%s: %d of %zu outputs differ", what, bad, a.size());
}

int main() {
    int distinct_models = 0;
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    api = (const ggml_soc_accel_api *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_soc_accel_api");
    if (!api) { printf("built without GGML_SOC_ACCEL\n"); return 1; }

    for (const shape & s : shapes) {
        for (int nth : {1, 4}) {
            for (int64_t cols : {1, 3}) {
                auto stock = run(be, s, GGML_TYPE_Q8_0, cols, nth, GGML_SOC_ACCEL_OFF);

                auto hal = run(be, s, GGML_TYPE_Q8_0, cols, nth, GGML_SOC_ACCEL_ON);
                if (memcmp(hal.data(), stock.data(), hal.size() * sizeof(float))) { distinct_models++; }
                ggml_soc_accel_stats st; api->get_stats(&st);
                expect_close(hal, stock, s.name);
                CHECK(api->tensor_hits(s.name) == 1, "%s nth=%d: hook hits %lld", s.name, nth, (long long) api->tensor_hits(s.name));
                CHECK(st.jobs == cols && st.rows == cols * s.rows, "%s: jobs=%lld rows=%lld", s.name, (long long) st.jobs, (long long) st.rows);

                run(be, s, GGML_TYPE_Q8_0, cols, nth, GGML_SOC_ACCEL_VALIDATE);
                api->get_stats(&st);
                CHECK(st.validated_rows == cols * s.rows && st.bad_rows == 0, "%s validate: bad_rows=%lld", s.name, (long long) st.bad_rows);
            }
        }
    }

    CHECK(distinct_models > 0, "fixtures do not distinguish golden hardware arithmetic from the CPU path");

    // the test must be able to fail: a corrupting backend is caught by validate mode
    const shape & small = shapes[0];
    auto stock = run(be, small, GGML_TYPE_Q8_0, 2, 4, GGML_SOC_ACCEL_OFF);
    run(be, small, GGML_TYPE_Q8_0, 2, 4, GGML_SOC_ACCEL_VALIDATE, &backend_corrupt);
    ggml_soc_accel_stats st; api->get_stats(&st);
    CHECK(corrupt_calls > 0 && st.bad_rows == 2 * small.rows, "validate missed corrupt rows: bad_rows=%lld", (long long) st.bad_rows);
    const shape aligned = {"aligned.weight", 896, 4};
    run(be, aligned, GGML_TYPE_Q8_0, 2, 4, GGML_SOC_ACCEL_VALIDATE, &backend_near, true);
    api->get_stats(&st);
    CHECK(st.bad_rows == 8, "interface error bound missed a small relative error: bad_rows=%lld", (long long) st.bad_rows);

    // a failing backend falls back to the CPU inside the op, also with 4 threads (no deadlock, right answer)
    auto fb = run(be, small, GGML_TYPE_Q8_0, 2, 4, GGML_SOC_ACCEL_ON, &backend_fail);
    api->get_stats(&st);
    expect_close(fb, stock, "backend fallback");
    CHECK(st.fallbacks[GGML_SOC_ACCEL_FB_BACKEND] == 2, "backend fallbacks %lld", (long long) st.fallbacks[GGML_SOC_ACCEL_FB_BACKEND]);

    // weights that are not in the device arena are a CPU fallback, not a device fault, also in strict mode
    auto miss = run(be, small, GGML_TYPE_Q8_0, 2, 4, GGML_SOC_ACCEL_ON, &backend_miss);
    api->get_stats(&st);
    expect_close(miss, stock, "not packed fallback");
    CHECK(st.fallbacks[GGML_SOC_ACCEL_FB_NOT_PACKED] == 2 && st.fallbacks[GGML_SOC_ACCEL_FB_BACKEND] == 0,
          "not packed fallbacks %lld", (long long) st.fallbacks[GGML_SOC_ACCEL_FB_NOT_PACKED]);
    api->set_strict(true);
    auto strict_miss = run(be, small, GGML_TYPE_Q8_0, 2, 4, GGML_SOC_ACCEL_ON, &backend_miss);
    api->set_strict(false);
    api->get_stats(&st);
    expect_close(strict_miss, stock, "strict not packed fallback");
    CHECK(st.fallbacks[GGML_SOC_ACCEL_FB_NOT_PACKED] == 2 && st.jobs == 0,
          "strict not packed fallbacks %lld", (long long) st.fallbacks[GGML_SOC_ACCEL_FB_NOT_PACKED]);

    // ineligible weights take the stock path and are counted
    auto q4 = run(be, small, GGML_TYPE_Q4_0, 2, 4, GGML_SOC_ACCEL_ON);
    auto q4_stock = run(be, small, GGML_TYPE_Q4_0, 2, 4, GGML_SOC_ACCEL_OFF);
    expect_close(q4, q4_stock, "q4_0");
    run(be, small, GGML_TYPE_Q4_0, 2, 4, GGML_SOC_ACCEL_ON);
    api->get_stats(&st);
    CHECK(st.fallbacks[GGML_SOC_ACCEL_FB_NOT_Q8_0] == 1 && st.jobs == 0, "q4_0 fallback count %lld", (long long) st.fallbacks[GGML_SOC_ACCEL_FB_NOT_Q8_0]);

    api->set_mode(GGML_SOC_ACCEL_ON);
    api->set_backend(NULL);
    ggml_backend_free(be);
    printf(n_failed ? "FAILED: %d checks\n" : "OK\n", n_failed);
    return n_failed ? 1 : 0;
}
