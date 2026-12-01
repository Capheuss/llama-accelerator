// The greedy fast path (common_sampler_greedy_ok, common_sampler_greedy_select; #31) against the sampler chain it
// replaces: llama-server's default chain with temperature 0, as common_sampler_init builds it, on random logits
// with logit biases and suppressed tokens. DRY is left out of the chain because it needs a vocabulary; at its
// default multiplier of 0 it returns before touching the candidates.
#include "sampling.h"
#include "llama.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::vector<llama_token_data> candidates(const std::vector<float> & logits) {
    std::vector<llama_token_data> cur(logits.size());
    for (size_t i = 0; i < logits.size(); i++) {
        cur[i] = { (llama_token) i, logits[i], 0.0f };
    }
    return cur;
}

// #119: the greedy pick's reference: the first index of the largest logit, a NaN never larger (the loop in
// common_sampler_greedy_select). Its no-bias fast path on aarch64 (NEON) must give the same token and logit.
static llama_token reference_greedy(const std::vector<float> & l, float * logit) {
    llama_token best = 0;
    float best_l = -INFINITY;
    for (llama_token i = 0; i < (llama_token) l.size(); i++) {
        if (i == 0 || l[i] > best_l) {
            best   = i;
            best_l = l[i];
        }
    }
    *logit = best_l;
    return best;
}

static bool check_unbiased(const std::vector<float> & l, const char * what) {
    float want_l = 0.0f, got_l = 0.0f;
    const llama_token want = reference_greedy(l, &want_l);
    const llama_token got  = common_sampler_greedy_select(l.data(), (int32_t) l.size(), {}, nullptr, 0, &got_l);
    const bool same_l = (std::isnan(want_l) && std::isnan(got_l)) || want_l == got_l;
    if (got != want || !same_l) {
        fprintf(stderr, "%s: fast path %d (%g), reference %d (%g)\n", what, got, got_l, want, want_l);
        return false;
    }
    return true;
}

int main() {
    const int32_t n_vocab = 4096;
    std::mt19937 rng(31);
    std::normal_distribution<float> logit(0.0f, 4.0f);
    std::uniform_int_distribution<int32_t> token(0, n_vocab - 1);
    common_params_sampling p; // the defaults llama-server starts from
    p.temp = 0.0f;
    assert(common_sampler_greedy_ok(p));
    int changed_by_bias = 0;
    for (int trial = 0; trial < 2000; trial++) {
        std::vector<float> logits(n_vocab);
        for (auto & l : logits) {
            l = logit(rng);
        }
        // biases: a few random ones, sometimes one that lifts a token to the top or suppresses the top token
        std::vector<llama_logit_bias> bias;
        for (int i = trial % 4; i > 0; i--) {
            bias.push_back({ token(rng), logit(rng) });
        }
        if (trial % 7 == 0) {
            bias.push_back({ token(rng), 40.0f });
        }
        const llama_token suppress[1] = { (llama_token) (std::max_element(logits.begin(), logits.end()) - logits.begin()) };
        const int32_t n_suppress = trial % 5 == 0 ? 1 : 0;
        std::vector<llama_logit_bias> merged = bias;
        for (int32_t i = 0; i < n_suppress; i++) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (!merged.empty()) {
            llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n_vocab, (int32_t) merged.size(), merged.data()));
        }
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, p.penalty_last_n, p.penalty_repeat, p.penalty_freq, p.penalty_present));
        llama_sampler_chain_add(chain, llama_sampler_init_top_n_sigma(p.top_n_sigma));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(p.top_k));
        llama_sampler_chain_add(chain, llama_sampler_init_typical(p.typ_p, p.min_keep));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(p.top_p, p.min_keep));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(p.min_p, p.min_keep));
        llama_sampler_chain_add(chain, llama_sampler_init_xtc(p.xtc_probability, p.xtc_threshold, p.min_keep, p.seed));
        llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(p.temp, p.dynatemp_range, p.dynatemp_exponent));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());

        auto a = candidates(logits);
        llama_token_data_array cur_a = { a.data(), a.size(), -1, false };
        llama_sampler_apply(chain, &cur_a);
        const llama_token want = cur_a.data[cur_a.selected].id;

        float got_logit = 0.0f;
        const llama_token got = common_sampler_greedy_select(logits.data(), n_vocab, bias, suppress, n_suppress, &got_logit);
        if (got != want || got_logit != cur_a.data[cur_a.selected].logit) {
            fprintf(stderr, "trial %d: fast path %d (%g), chain %d (%g)\n", trial, got, got_logit, want, cur_a.data[cur_a.selected].logit);
            return 1;
        }
        llama_sampler_free(chain);
        changed_by_bias += got != suppress[0];
    }
    assert(changed_by_bias > 0); // the bias and suppress cases moved the answer at least once

    // the fast path stays off whenever a sampler before greedy could drop the top token, or the chain ends in dist
    const auto off = [](void (*set)(common_params_sampling &)) {
        common_params_sampling q;
        q.temp = 0.0f;
        set(q);
        return !common_sampler_greedy_ok(q);
    };
    assert(off([](common_params_sampling & q) { q.temp = 0.8f; }));
    assert(off([](common_params_sampling & q) { q.n_probs = 5; }));
    assert(off([](common_params_sampling & q) { q.penalty_repeat = 1.1f; }));
    assert(off([](common_params_sampling & q) { q.dry_multiplier = 0.8f; }));
    assert(off([](common_params_sampling & q) { q.typ_p = 0.9f; }));
    assert(off([](common_params_sampling & q) { q.xtc_probability = 0.5f; }));
    assert(off([](common_params_sampling & q) { q.mirostat = 2; }));
    assert(off([](common_params_sampling & q) { q.samplers.push_back(COMMON_SAMPLER_TYPE_INFILL); }));
    // ...and on where they are neutral: no penalty window, or top-k 1 last after a positive temperature
    assert(!off([](common_params_sampling & q) { q.penalty_repeat = 1.1f; q.penalty_last_n = 0; }));
    assert(!off([](common_params_sampling & q) {
        q.temp = 0.8f;
        q.top_k = 1;
        q.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_K };
    }));
    puts("greedy fast path: same token as the default chain on 2000 random vocabularies with biases and suppression; refuses non-neutral samplers PASS");
    // ties, infinities, NaN, sizes the vector path does not take
    {
        std::mt19937 r2(119);
        std::normal_distribution<float> g(0.0f, 4.0f);
        int cases = 0;
        for (int32_t n : { 4096, 4095, 4100, 8, 4, 3, 1 }) {
            for (int k = 0; k < 50; k++) {
                std::vector<float> l(n);
                for (auto & v : l) {
                    v = g(r2);
                }
                const int32_t a = (int32_t) (r2() % n), b = (int32_t) (r2() % n);
                switch (k % 6) {
                    case 0: l[a] = l[b] = 100.0f; break;                               // a tie for the maximum
                    case 1: for (auto & v : l) { v = -INFINITY; } break;               // all -inf
                    case 2: l[a] = INFINITY; l[b] = INFINITY; break;                   // +inf, maybe twice
                    case 3: l[a] = NAN; break;                                         // a NaN somewhere
                    case 4: l[0] = NAN; break;                                         // a NaN first
                    default: for (auto & v : l) { v = (float) (int) v; } break;        // many ties
                }
                if (!check_unbiased(l, "unbiased")) {
                    return 1;
                }
                cases++;
            }
        }
        printf("unbiased greedy: %d cases (ties, infinities, NaN, odd sizes) match the reference\n", cases);
    }
    return 0;
}
