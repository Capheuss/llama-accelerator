// Golden vectors from a real model run (#104).
//
//   capture_vectors MODEL.gguf PROMPT.txt OUT_DIR [--gen N]
//
// Runs MODEL in llama.cpp (CPU, one thread, weights in their GGUF layout: no repacking) on the prompt text
// (BOS + the text, already in the model's chat format), then N greedy decode steps (default 1). An eval
// callback sees every node as it is computed:
//
//   - every mul_mat whose first operand is a model weight (Q8_0 or Q4_0): one SOCGEMV2 file (gemv_exact.h)
//     with the whole weight matrix as records, the job's activations, the exact golden results and ggml's
//     CPU vec_dot on the same records. The activation is the mul_mat's real F32 input, quantized with ggml's reference
//     quantize_row_q8_0_ref (the scalar algorithm the HAL and the whole-model engine implement).
//     Prompt processing: the first SOC_ACCEL_MAX_VECS tokens' columns form one job (the HAL's job size);
//     decode: 1 vector.
//       OUT_DIR/pp/<weight>.bin, OUT_DIR/dec<k>/<weight>.bin
//   - the whole-model reference tensors (ggml's F32 values): per layer attn_norm, Qcur and Kcur (after
//     RoPE), Vcur, kq_soft_max and kqv (without flash attention), kqv_out, attn_out, ffn_inp (residual),
//     ffn_norm, ffn_gate, ffn_up, ffn_swiglu, ffn_out (the down projection, then the residual), l_out;
//     then result_norm and result_output (logits).
//       OUT_DIR/<phase>/ref/<name>.f32, raw little-endian F32 in ggml order (ne0 fastest); shapes in
//       OUT_DIR/<phase>/ref/shapes.txt ("name ne0 ne1 ne2 ne3"). A name seen twice in one layer gets #2.
//   OUT_DIR/run.txt: the model, tokens, generated tokens, and how many activation records differ from the
//   host CPU's own quantizer (ggml's from_float for Q8_0), which ggml's results were computed from.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama.h"

extern "C" {
#include "gemv_exact.h"
#include "gemv_q8_0.h"
}

#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

extern "C" void quantize_row_q8_0_ref(const float * x, void * y, int64_t k);

namespace {

struct state {
    std::string                out;
    std::string                phase;
    std::map<std::string, int> seen;  // name -> times seen this phase
    std::ofstream              shapes;
    long                       act_records = 0, act_differ = 0, files = 0, refs = 0, mm_checked = 0, mm_bad = 0;
};

void mkdirs(const std::string & p) {
    std::string cur;
    std::stringstream ss(p);
    for (std::string part; std::getline(ss, part, '/');) {
        cur += part + "/";
        mkdir(cur.c_str(), 0755);
    }
}

bool is_weight_mm(const ggml_tensor * t) {
    if (t->op != GGML_OP_MUL_MAT || !t->src[0] || !t->src[1]) {
        return false;
    }
    const ggml_tensor * w = t->src[0];
    const size_t        n = strlen(w->name);
    return n > 7 && !strcmp(w->name + n - 7, ".weight") && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0) &&
           t->src[1]->type == GGML_TYPE_F32;
}

bool is_ref(const ggml_tensor * t) {
    static const char * names[] = { "attn_norm", "Qcur", "Kcur", "Vcur", "kq_soft_max", "kqv", "kqv_out",
                                    "attn_out", "ffn_inp", "ffn_norm", "ffn_gate", "ffn_up", "ffn_swiglu",
                                    "ffn_out", "l_out", "result_norm", "result_output" };
    std::string n = t->name;
    if (n.find(' ') != std::string::npos) {  // "(view)", "(permuted)", "(reshaped)": other layouts of a kept tensor
        return false;
    }
    const size_t dash = n.rfind('-');
    if (dash != std::string::npos && dash + 1 < n.size() && isdigit((unsigned char) n[dash + 1])) {
        n = n.substr(0, dash);
    }
    for (const char * x : names) {
        if (n == x) {
            return t->type == GGML_TYPE_F32;
        }
    }
    return false;
}

std::vector<uint8_t> read_tensor(const ggml_tensor * t) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    return buf;
}

// Element (i0, i1) of an F32 tensor read whole, through its strides.
float f32_at(const ggml_tensor * t, const std::vector<uint8_t> & raw, int64_t i0, int64_t i1) {
    float v;
    memcpy(&v, raw.data() + i0 * t->nb[0] + i1 * t->nb[1], sizeof(v));
    return v;
}

void write_gemv(state & st, const ggml_tensor * mm) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const uint32_t cols = (uint32_t) w->ne[0], rows = (uint32_t) w->ne[1];
    const uint32_t fmt  = w->type == GGML_TYPE_Q8_0 ? SOC_FMT_Q8_0 : SOC_FMT_Q4_0;
    const uint32_t vecs = (uint32_t) std::min<int64_t>(x->ne[1], SOC_ACCEL_MAX_VECS);
    if (cols % SOC_ACCEL_BLOCK || cols > SOC_ACCEL_MAX_COLS || x->ne[2] != 1 || x->ne[3] != 1) {
        fprintf(stderr, "skip %s: %u cols, src1 %lld x %lld x %lld\n", w->name, cols, (long long) x->ne[1],
                (long long) x->ne[2], (long long) x->ne[3]);
        return;
    }
    const size_t wb = soc_weight_record_bytes(fmt, cols), ab = SOC_ACCEL_RECORD_BYTES(cols);
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;

    // weights: the GGUF rows, repacked into records
    const std::vector<uint8_t> wraw = read_tensor(w);
    std::vector<uint8_t>       W((size_t) rows * wb);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t * row = wraw.data() + (size_t) r * w->nb[1];
        if (fmt == SOC_FMT_Q8_0) {
            soc_gemv_pack_row(cols, (const soc_q8_0_block *) row, W.data() + (size_t) r * wb);
        } else {
            soc_q4_0_pack_row(cols, (const soc_q4_0_block *) row, W.data() + (size_t) r * wb);
        }
    }

    // activations: reference quantizer; also compare with the host CPU's own
    const std::vector<uint8_t> xraw = read_tensor(x);
    const ggml_from_float_t    cpu_q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    std::vector<uint8_t>       A((size_t) vecs * ab);
    std::vector<float>         xv(cols);
    std::vector<soc_q8_0_block> qb((size_t) vecs * nb), qc(nb);
    std::vector<int>            same_as_cpu(vecs);
    for (uint32_t v = 0; v < vecs; v++) {
        for (uint32_t i = 0; i < cols; i++) {
            xv[i] = f32_at(x, xraw, i, v);
        }
        soc_q8_0_block * q = qb.data() + (size_t) v * nb;
        quantize_row_q8_0_ref(xv.data(), q, cols);
        cpu_q8(xv.data(), qc.data(), cols);
        same_as_cpu[v] = memcmp(q, qc.data(), nb * sizeof(soc_q8_0_block)) == 0;
        st.act_records++;
        st.act_differ += !same_as_cpu[v];
        soc_gemv_pack_row(cols, q, A.data() + (size_t) v * ab);
    }

    // results: exact golden, and ggml's CPU dot product (this host's vec_dot) on the same records.
    // The model's own mul_mat output must agree with the exact result too, for every vector whose
    // activation the CPU quantized identically; it is checked here and counted in run.txt.
    const size_t       stride = SOC_GEMV_RES_STRIDE(rows);
    std::vector<float> R((size_t) vecs * stride), E((size_t) vecs * rows), G((size_t) vecs * rows);
    soc_gemv_exact_job(fmt, rows, cols, vecs, W.data(), A.data(), R.data());
    const ggml_vec_dot_t       vec_dot = ggml_get_type_traits_cpu(w->type)->vec_dot;
    const std::vector<uint8_t> graw    = read_tensor(mm);
    for (uint32_t v = 0; v < vecs; v++) {
        for (uint32_t r = 0; r < rows; r++) {
            const float e = R[v * stride + r];
            float       g;
            vec_dot((int) cols, &g, 0, wraw.data() + (size_t) r * w->nb[1], 0, qb.data() + (size_t) v * nb, 0, 1);
            E[(size_t) v * rows + r] = e;
            G[(size_t) v * rows + r] = g;
            if (same_as_cpu[v]) {
                const double S = soc_gemv_row_abs_sum_fmt(fmt, cols, W.data() + (size_t) r * wb, A.data() + (size_t) v * ab);
                st.mm_checked++;
                st.mm_bad += !soc_gemv_close(f32_at(mm, graw, r, v), e, cols, S);
            }
        }
    }

    soc_gemv_vec2_header h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, SOC_GEMV_VEC2_MAGIC, 8);
    h.fmt  = fmt;
    h.rows = rows;
    h.cols = cols;
    h.vecs = vecs;
    const std::string label = st.phase + ":" + w->name;  // cut to 63 bytes, NUL-terminated by the memset
    memcpy(h.name, label.data(), std::min(label.size(), sizeof(h.name) - 1));
    const std::string dir = st.out + "/" + st.phase;
    std::string       name = w->name;
    if (st.seen[name]++) {  // a weight used twice in one phase (not expected for llama)
        name += "#" + std::to_string(st.seen[name]);
    }
    const std::string path = dir + "/" + name + ".bin";
    FILE *            f    = fopen(path.c_str(), "wb");
    if (!f) {
        perror(path.c_str());
        exit(1);
    }
    fwrite(&h, sizeof(h), 1, f);
    fwrite(W.data(), 1, W.size(), f);
    fwrite(A.data(), 1, A.size(), f);
    fwrite(E.data(), sizeof(float), E.size(), f);
    fwrite(G.data(), sizeof(float), G.size(), f);
    fclose(f);
    st.files++;
}

void write_ref(state & st, const ggml_tensor * t) {
    std::string name = t->name;
    if (st.seen[name]++) {
        name += "#" + std::to_string(st.seen[name]);
    }
    // contiguous copy in ggml order
    const std::vector<uint8_t> raw = read_tensor(t);
    std::vector<float>         out;
    out.reserve(ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                    float v;
                    memcpy(&v, raw.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], 4);
                    out.push_back(v);
                }
            }
        }
    }
    const std::string path = st.out + "/" + st.phase + "/ref/" + name + ".f32";
    FILE *            f    = fopen(path.c_str(), "wb");
    if (!f) {
        perror(path.c_str());
        exit(1);
    }
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    st.shapes << name << " " << t->ne[0] << " " << t->ne[1] << " " << t->ne[2] << " " << t->ne[3] << "\n";
    st.refs++;
}

bool callback(ggml_tensor * t, bool ask, void * ud) {
    state & st = *(state *) ud;
    if (ask) {
        return is_weight_mm(t) || is_ref(t);
    }
    if (is_weight_mm(t)) {
        write_gemv(st, t);
    }
    if (is_ref(t)) {
        write_ref(st, t);
    }
    return true;
}

void start_phase(state & st, const std::string & phase) {
    st.phase = phase;
    st.seen.clear();
    mkdirs(st.out + "/" + phase + "/ref");
    if (st.shapes.is_open()) {
        st.shapes.close();
    }
    st.shapes.open(st.out + "/" + phase + "/ref/shapes.txt");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf PROMPT.txt OUT_DIR [--gen N]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1], out = argv[3];
    int               n_gen = 1;
    if (argc > 5 && !strcmp(argv[4], "--gen")) {
        n_gen = atoi(argv[5]);
    }
    std::ifstream     pf(argv[2], std::ios::binary);
    std::stringstream ps;
    ps << pf.rdbuf();
    const std::string prompt = ps.str();
    if (prompt.empty()) {
        fprintf(stderr, "empty prompt %s\n", argv[2]);
        return 2;
    }

    ggml_backend_load_all();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers       = 0;
    mp.use_extra_bufts    = false;  // weights stay in the GGUF layout (no CPU repacking)
    llama_model * model   = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks(prompt.size() + 8);
    const int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), (int) toks.size(), true, false);
    if (n <= 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    toks.resize(n);

    state st;
    st.out = out;
    mkdirs(out);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                = 512;
    cp.n_batch              = 512;
    cp.n_ubatch             = 512;
    cp.n_threads            = 1;
    cp.n_threads_batch      = 1;
    cp.flash_attn_type      = LLAMA_FLASH_ATTN_TYPE_DISABLED;  // explicit softmax and kqv tensors
    cp.cb_eval              = callback;
    cp.cb_eval_user_data    = &st;
    llama_context * ctx     = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }

    start_phase(st, "pp");
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), (int32_t) toks.size()))) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }
    std::vector<llama_token> gen;
    for (int k = 0; k < n_gen; k++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token   best   = 0;
        for (int i = 1; i < llama_vocab_n_tokens(vocab); i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        gen.push_back(best);
        start_phase(st, "dec" + std::to_string(k));
        if (llama_decode(ctx, llama_batch_get_one(&gen.back(), 1))) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
    }
    st.shapes.close();

    std::ofstream run(out + "/run.txt");
    run << "model " << model_path << "\nprompt_tokens " << n << "\ntokens";
    for (llama_token t : toks) {
        run << " " << t;
    }
    run << "\ngenerated";
    for (llama_token t : gen) {
        char piece[64] = { 0 };
        llama_token_to_piece(vocab, t, piece, sizeof(piece) - 1, 0, false);
        run << " " << t << ":" << piece;
    }
    run << "\ngemv_files " << st.files << "\nref_tensors " << st.refs << "\nactivation_records " << st.act_records
        << "\nactivation_records_differing_from_host_cpu_quantizer " << st.act_differ
        << "\nmodel_mul_mat_results_checked " << st.mm_checked << "\nmodel_mul_mat_results_beyond_tolerance " << st.mm_bad
        << "\n";
    printf("%s: %d prompt tokens, %d generated, %ld GEMV files, %ld reference tensors; %ld of %ld activation records "
           "differ from the host CPU quantizer; model mul_mat vs exact: %ld of %ld beyond tolerance\n",
           out.c_str(), n, n_gen, st.files, st.refs, st.act_differ, st.act_records, st.mm_bad, st.mm_checked);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return st.mm_bad != 0;
}
