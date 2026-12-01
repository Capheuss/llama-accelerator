#pragma once

// #119: a profiler for llama-server's per-token CPU cost. Only a build configured with -DLLAMA_PROF=ON has it
// (it defines LLAMA_PROF); the default build, which the grader runs, compiles every hook below to nothing.
//
// Each phase records wall time (CLOCK_MONOTONIC) and the calling thread's CPU time (CLOCK_THREAD_CPUTIME_ID).
// On the one-CPU MRD board, wall - CPU of a main-loop phase is time other threads (the HTTP thread, the
// benchmark client, the kernel) ran while that phase was in progress.
//
// Main loop: one update_slots() call is one iteration. Its phases are kept in a scratch record and committed at
// the end of the iteration into one of two buckets: "decode" (the batch held one token and a token was sampled:
// a generation step) or "other" (prompt batches, idle passes). The gap between two iterations (task queue,
// result posting) goes with the iteration that follows it.
//
// HTTP thread: per streamed chunk, the wait in rd.next (idle while the main loop works), the result's update()
// (update_chat_msg, binned by the number of tokens generated so far), the chunk's formatting, and the time
// between returning a chunk to httplib and httplib asking for the next (the socket write).

#ifdef LLAMA_PROF

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <mutex>
#include <string>
#include <sys/resource.h>

namespace sprof {

enum phase : int {
    // main loop
    GAP,           // between update_slots() calls
    PRE_DECODE,    // pre_decode(): batch building, KV bookkeeping
    DECODE,        // llama_decode() of the batch, the engine's token job included
    POST_DECODE,   // post_decode() as a whole (contains the next five)
    SAMPLE,        // the sampler (greedy fast path or chain)
    PIECE,         // common_token_to_piece
    PROBS,         // populate_token_probs (n_probs requests only)
    PROCESS_TOKEN, // process_token(): stop strings, limits, send_partial_response
    SEND_PARTIAL,  // send_partial_response(): building and queueing the partial result
    N_MAIN,
    // HTTP thread, per streamed chunk
    H_WAIT = N_MAIN, // rd.next: waiting for and receiving the result, update() included
    H_UPDATE,        // result->update(state): update_chat_msg
    H_FORMAT,        // the chunk's text: to_sse_oaicompat_chat_text or to_json + format
    H_WRITE,         // after the lambda returns until httplib calls it again
    N_PHASE,
};

static const char * const phase_name[N_PHASE] = {
    "gap", "pre_decode", "decode", "post_decode", "  sample", "  piece", "  probs", "  process_token", "    send_partial",
    "http_wait", "  http_update", "http_format", "http_write",
};

struct acc {
    int64_t wall_ns = 0;
    int64_t cpu_ns  = 0;
    int64_t n       = 0;
    void add(int64_t w, int64_t c) { wall_ns += w; cpu_ns += c; n++; }
    void add(const acc & o) { wall_ns += o.wall_ns; cpu_ns += o.cpu_ns; n += o.n; }
};

static inline int64_t ns_of(clockid_t id) {
    timespec ts;
    clock_gettime(id, &ts);
    return (int64_t) ts.tv_sec * 1000000000 + ts.tv_nsec;
}
static inline int64_t wall_now() { return ns_of(CLOCK_MONOTONIC); }
static inline int64_t cpu_now()  { return ns_of(CLOCK_THREAD_CPUTIME_ID); }

constexpr int N_BINS = 9; // update_chat_msg by tokens generated so far: 0-31, 32-63, ..., 224-255, 256+

struct state {
    std::mutex mtx; // the HTTP side may run on several threads; the main loop is one thread
    // main loop
    acc  scratch[N_MAIN];          // this iteration
    acc  decode_bucket[N_MAIN];    // committed generation steps
    acc  other_bucket[N_MAIN];     // everything else
    int64_t n_decode_steps = 0, n_other_steps = 0;
    int64_t iter_end_wall = 0, iter_end_cpu = 0;
    int  batch_tokens = 0;
    bool sampled      = false;
    // HTTP
    acc  http[N_PHASE];
    acc  update_bin[N_BINS];
    int64_t chunks = 0;
};

inline state & S() { static state s; return s; }

// A scoped main-loop phase.
struct scope {
    int p; int64_t w0, c0;
    explicit scope(int p_) : p(p_), w0(wall_now()), c0(cpu_now()) {}
    ~scope() { S().scratch[p].add(wall_now() - w0, cpu_now() - c0); }
};

// A scoped HTTP-thread phase.
struct hscope {
    int p; int64_t w0, c0;
    explicit hscope(int p_) : p(p_), w0(wall_now()), c0(cpu_now()) {}
    ~hscope() {
        const int64_t w = wall_now() - w0, c = cpu_now() - c0;
        std::lock_guard<std::mutex> lk(S().mtx);
        S().http[p].add(w, c);
    }
};

inline void iter_begin() {
    auto & s = S();
    if (s.iter_end_wall) {
        s.scratch[GAP].add(wall_now() - s.iter_end_wall, cpu_now() - s.iter_end_cpu);
    }
}

inline void iter_end() {
    auto & s = S();
    const bool decode_step = s.batch_tokens == 1 && s.sampled;
    acc * dst = decode_step ? s.decode_bucket : s.other_bucket;
    for (int i = 0; i < N_MAIN; i++) { dst[i].add(s.scratch[i]); s.scratch[i] = acc(); }
    (decode_step ? s.n_decode_steps : s.n_other_steps)++;
    s.batch_tokens = 0;
    s.sampled      = false;
    s.iter_end_wall = wall_now();
    s.iter_end_cpu  = cpu_now();
}

inline void note_batch(int n_tokens) { S().batch_tokens += n_tokens; }
inline void note_sampled() { S().sampled = true; }

inline void note_update(int64_t n_decoded, int64_t w, int64_t c) {
    int b = (int) (n_decoded / 32);
    b = b < 0 ? 0 : (b >= N_BINS ? N_BINS - 1 : b);
    std::lock_guard<std::mutex> lk(S().mtx);
    S().update_bin[b].add(w, c);
}

inline void http_chunk_done() {
    std::lock_guard<std::mutex> lk(S().mtx);
    S().chunks++;
}

inline void print_row(const char * name, const acc & a, int64_t per) {
    const double d = per > 0 ? (double) per : 1.0;
    fprintf(stderr, "sprof: %-18s n %9" PRId64 "  wall %9.1f us  cpu %9.1f us  other-threads %8.1f us  (per %s)\n", name, a.n,
            a.wall_ns / d / 1e3, a.cpu_ns / d / 1e3, (a.wall_ns - a.cpu_ns) / d / 1e3, per > 0 ? "step" : "-");
}

inline void print_threads() {
    // utime and stime of every thread of this process, from /proc/self/task/<tid>/stat (clock ticks)
    DIR * d = opendir("/proc/self/task");
    if (!d) { return; }
    const long hz = 100; // USER_HZ on this kernel
    while (dirent * e = readdir(d)) {
        if (e->d_name[0] == '.') { continue; }
        char path[300], buf[512];
        snprintf(path, sizeof(path), "/proc/self/task/%s/stat", e->d_name);
        FILE * f = fopen(path, "r");
        if (!f) { continue; }
        const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = 0;
        char * l = strchr(buf, '('), * r = strrchr(buf, ')');
        if (!l || !r) { continue; }
        std::string comm(l + 1, r);
        unsigned long ut = 0, st = 0;
        // after ") ": state ppid pgrp session tty_nr tpgid flags minflt cminflt majflt cmajflt utime stime
        sscanf(r + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu", &ut, &st);
        fprintf(stderr, "sprof: thread %-8s %-16s user %8.2f s  sys %8.2f s\n", e->d_name, comm.c_str(), (double) ut / hz, (double) st / hz);
    }
    closedir(d);
}

inline void report() {
    auto & s = S();
    std::lock_guard<std::mutex> lk(s.mtx);
    fprintf(stderr, "sprof: ---- main loop, generation steps (batch of 1 token, sampled): %" PRId64 " steps, per step ----\n", s.n_decode_steps);
    acc tot;
    for (int i = 0; i < N_MAIN; i++) {
        print_row(phase_name[i], s.decode_bucket[i], s.n_decode_steps);
        if (i == GAP || i == PRE_DECODE || i == DECODE || i == POST_DECODE) { tot.add(s.decode_bucket[i]); }
    }
    tot.n = s.n_decode_steps;
    print_row("total", tot, s.n_decode_steps);
    fprintf(stderr, "sprof: ---- main loop, other iterations: %" PRId64 ", totals in ms ----\n", s.n_other_steps);
    for (int i = 0; i < N_MAIN; i++) {
        fprintf(stderr, "sprof: %-18s n %9" PRId64 "  wall %10.1f ms  cpu %10.1f ms\n", phase_name[i], s.other_bucket[i].n,
                s.other_bucket[i].wall_ns / 1e6, s.other_bucket[i].cpu_ns / 1e6);
    }
    fprintf(stderr, "sprof: ---- HTTP thread, streamed chunks: %" PRId64 ", per chunk ----\n", s.chunks);
    for (int i = N_MAIN; i < N_PHASE; i++) { print_row(phase_name[i], s.http[i], s.chunks); }
    fprintf(stderr, "sprof: ---- update_chat_msg by tokens generated so far, per call ----\n");
    for (int b = 0; b < N_BINS; b++) {
        char name[32];
        snprintf(name, sizeof(name), b == N_BINS - 1 ? "%d+" : "%d-%d", b * 32, b * 32 + 31);
        print_row(name, s.update_bin[b], s.update_bin[b].n);
    }
    rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        fprintf(stderr, "sprof: process user %.2f s  sys %.2f s  vol-ctxsw %ld  invol-ctxsw %ld\n",
                ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6, ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6, ru.ru_nvcsw, ru.ru_nivcsw);
    }
    print_threads();
}

inline void install() {
    static bool done = false;
    if (!done) { done = true; atexit([] { report(); }); }
}

// One update_slots() call: begins the iteration and commits it on every return path.
struct iter_guard {
    iter_guard() { install(); iter_begin(); }
    ~iter_guard() { iter_end(); }
};

// One call of a stream's chunk callback. The time since the same stream's previous call returned is the socket
// write (httplib writes the chunk, then asks for the next); the first call of a stream has none.
struct hcall {
    const void * res;
    explicit hcall(const void * res_) : res(res_) {
        auto & t = tl();
        if (t.res == res) {
            const int64_t w = wall_now() - t.wall, c = cpu_now() - t.cpu;
            std::lock_guard<std::mutex> lk(S().mtx);
            S().http[H_WRITE].add(w, c);
        }
    }
    ~hcall() { auto & t = tl(); t.res = res; t.wall = wall_now(); t.cpu = cpu_now(); }
    struct last { const void * res = nullptr; int64_t wall = 0, cpu = 0; };
    static last & tl() { thread_local last l; return l; }
};

} // namespace sprof

#define SPROF_SCOPE(p)        sprof::scope  sprof_scope_##p(sprof::p)
#define SPROF_HSCOPE(p)       sprof::hscope sprof_hscope_##p(sprof::p)
#define SPROF_ITER_GUARD()    sprof::iter_guard sprof_iter_guard_
#define SPROF_HCALL(res)      sprof::hcall sprof_hcall_(res)
#define SPROF_BATCH(n)        sprof::note_batch(n)
#define SPROF_SAMPLED()       sprof::note_sampled()
#define SPROF_CHUNK()         sprof::http_chunk_done()

#else

#define SPROF_SCOPE(p)        ((void) 0)
#define SPROF_HSCOPE(p)       ((void) 0)
#define SPROF_ITER_GUARD()    ((void) 0)
#define SPROF_HCALL(res)      ((void) 0)
#define SPROF_BATCH(n)        ((void) 0)
#define SPROF_SAMPLED()       ((void) 0)
#define SPROF_CHUNK()         ((void) 0)

#endif
