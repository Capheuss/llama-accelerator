#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "soc_accel.h"
#include "gemv_q8_0.h"
#include "soc_accel_v3.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "ggml-backend-impl.h"
#ifdef __linux__
#include "soc_accel_uapi.h"
#include <errno.h>
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

struct buffer { unsigned char * cpu; uint32_t bus; size_t size, used; };
struct piece { const void * source; size_t stride; int64_t rows, cols; struct buffer * buffer; size_t offset; struct piece * next; };
static int fd = -1;
static volatile uint32_t * regs;
static void * reg_mapping;
// buffers[0]: activations, uncached; buffers[1]: results, cacheable (#77); weights from FIRST_WEIGHT on.
#define FIRST_WEIGHT 2u
static struct buffer buffers[SOC_ACCEL_MAX_BUFFERS];
static unsigned n_buffers;
static struct piece * pieces;
static bool failed;
static char init_error[192];
const char * soc_accel_dev_error(void) { return init_error; }
static uint32_t max_vecs = 1;
static const void * rejected[1024];
static size_t n_rejected;
static size_t weight_bytes;
static size_t weight_limit = SIZE_MAX;
static uint64_t repack_ns, jobs, timeouts, errors, packed_tensors, skipped_tensors;
// Interface 2.0 (INTERFACE.md 11): the design code, 0 on v2; the token job needs the ENGINE bit.
static uint32_t v3_design;
static bool v3_engine;
static struct buffer * eng_image, * eng_kv, * eng_logits;
static uint32_t eng_bytes, eng_layers, eng_vocab;
static uint64_t eng_jobs;
// SOC_ACCEL_TIMERS=1: per-phase time of soc_accel_dev_batch, summed over the run and printed at exit (#25).
// The eng_ rows time the v3 token job (#31 step 5.5), per token job.
// #119: eng_poll is AP_START to finished, eng_wait only the time spent in the poll loop (the rest of eng_poll overlapped
// with other work: the token job is asynchronous, see soc_accel_dev_engine_token_start).
enum { T_NAN, T_LOOKUP, T_PACK, T_REGS, T_POLL, T_CIVAC, T_COPY, T_TOTAL, T_ENG_REGS, T_ENG_POLL, T_ENG_CIVAC, T_ENG_CONVERT, T_ENG_TOTAL,
       T_ENG_WAIT, T_COUNT };
static const char * const t_names[T_COUNT] = { "nan_scan", "lookup", "act_pack", "reg_writes", "poll", "civac", "copy_out", "total",
                                               "eng_reg_writes", "eng_poll", "eng_civac", "eng_convert", "eng_total", "eng_wait" };
// #119: how the token job waits for the engine (SOC_ACCEL_POLL overrides the build's default; only the token job,
// v2's short GEMV jobs always spin):
//   spin   read AP_CTRL back to back. The reads slow the engine itself (~870 against ~700 us a token, #119).
//   yield  sched_yield() between reads, so the server's other threads and the client (one CPU in MRD mode) run.
//   pace   one AP_CTRL read every SOC_ACCEL_POLL_NS (default 5,000 ns), waiting on the CPU's own counter (no bus
//          traffic, no syscall) in between.
//   irq    sleep until the core's done interrupt (pl_ps_irq0) through PYNQ's UIO node "fabric" (0xA0000000, which
//          holds that IRQ): IER = done and GIE = 1 while the engine is loaded, ISR cleared and the IRQ re-armed
//          (write 1) before each job, poll() on the UIO fd with the job's deadline. AP_CTRL still decides that the job
//          is done (a stray event cannot end the wait). No UIO node: spin, with the reason printed.
enum poll_mode { POLL_SPIN, POLL_YIELD, POLL_PACE, POLL_IRQ };
static const char * const poll_names[] = { "spin", "yield", "pace", "irq" };
#ifndef SOC_ACCEL_POLL_DEFAULT
#define SOC_ACCEL_POLL_DEFAULT POLL_PACE
#endif
static enum poll_mode poll_mode = SOC_ACCEL_POLL_DEFAULT;
static uint64_t poll_ns = 5000, poll_ticks;
static int uio_fd = -1;
// #119: the outstanding token job; unconverted: the last job finished without an out, its logits still in eng_logits
static struct { bool pending, unconverted; float * out; uint64_t start; } eng_job;
static uint64_t n_yields, n_reads, n_irqs;
static uint64_t t_ticks[T_COUNT], t_calls;
static bool timing;
// Not clock_gettime: the host test replaces it to drive the poll loop.
static uint64_t counter(void) {
#if defined(__aarch64__)
    uint64_t t;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t));
    return t;
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (uint64_t) ts.tv_sec * 1000000000ull + ts.tv_nsec;
#endif
}
static uint64_t counter_hz(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ull;
#endif
}
#define T_MARK(phase, since) do { if (timing) { uint64_t t_ = counter(); t_ticks[phase] += t_ - (since); (since) = t_; } } while (0)
static void invalidate(const void * data, size_t size) {
    uintptr_t start = (uintptr_t) data;
    bool overlaps = false;
    for (struct piece * p = pieces; p; p = p->next) {
        uintptr_t source = (uintptr_t) p->source;
        size_t span = (p->rows - 1) * p->stride + (size_t) p->cols / 32 * 34;
        if (source >= start ? source - start < size : start - source < span) { overlaps = true; break; }
    }
    for (size_t i = 0; i < n_rejected; i++) {
        uintptr_t source = (uintptr_t) rejected[i];
        if (source >= start && source - start < size) { overlaps = true; }
    }
    if (!overlaps) { return; }
    while (pieces) { struct piece * next = pieces->next; free(pieces); pieces = next; }
    for (unsigned i = FIRST_WEIGHT; i < n_buffers; i++) { buffers[i].used = 0; }
    n_rejected = 0;
}
static uint32_t rd(unsigned off);
static void wr(unsigned off, uint32_t value);
static void cleanup(void) {
    ggml_backend_cpu_set_invalidation_callback(NULL);
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    fprintf(stderr, "soc_accel: arena_bytes=%zu packed_tensors=%llu skipped_tensors=%llu repack_ns=%llu device_jobs=%llu timeouts=%llu errors=%llu peak_rss_kb=%ld\n",
            weight_bytes, (unsigned long long) packed_tensors, (unsigned long long) skipped_tensors,
            (unsigned long long) repack_ns, (unsigned long long) jobs,
            (unsigned long long) timeouts, (unsigned long long) errors, usage.ru_maxrss);
    if (v3_design) {
        fprintf(stderr, "soc_accel: v3 design=%u engine=%d image_bytes=%u layers=%u vocab=%u token_jobs=%llu poll=%s poll_ns=%llu "
                "reads=%llu yields=%llu irqs=%llu\n", v3_design, v3_engine, eng_bytes, eng_layers, eng_vocab, (unsigned long long) eng_jobs,
                poll_names[poll_mode], (unsigned long long) poll_ns, (unsigned long long) n_reads, (unsigned long long) n_yields,
                (unsigned long long) n_irqs);
    }
    if (uio_fd >= 0) {
        wr(SOC_ACCEL_GIE, 0); // #119: the interrupt off again, as the start-up leaves it (INTERFACE.md 6.1)
        wr(SOC_ACCEL_IER, 0);
        const uint32_t isr = rd(SOC_ACCEL_ISR);
        if (isr) { wr(SOC_ACCEL_ISR, isr); }
        close(uio_fd);
        uio_fd = -1;
    }
    if (timing) {
        const double ns = 1e9 / (double) counter_hz();
        fprintf(stderr, "soc_accel: timers calls=%llu device_jobs=%llu token_jobs=%llu\n", (unsigned long long) t_calls,
                (unsigned long long) jobs, (unsigned long long) eng_jobs);
        for (int i = 0; i < T_COUNT; i++) {
            const uint64_t n = i >= T_ENG_REGS ? eng_jobs : jobs;
            fprintf(stderr, "soc_accel: timer %s total_ns=%.0f per_job_ns=%.0f\n", t_names[i], t_ticks[i] * ns,
                    n ? t_ticks[i] * ns / (double) n : 0.0);
        }
    }
    while (pieces) { struct piece * next = pieces->next; free(pieces); pieces = next; }
    for (unsigned i = 0; i < n_buffers; i++) { munmap(buffers[i].cpu, buffers[i].size); }
    if (reg_mapping) { munmap(reg_mapping, SOC_ACCEL_MAP_SIZE); }
    if (fd >= 0) { close(fd); }
}
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
static void barrier(void) {
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}
static uint32_t rd(unsigned off) { return regs[off / 4]; }
static void wr(unsigned off, uint32_t value) { regs[off / 4] = value; }
static struct buffer * alloc_buffer(size_t size, uint32_t flags) {
    if (n_buffers == SOC_ACCEL_MAX_BUFFERS) { return NULL; }
    if (n_buffers >= FIRST_WEIGHT && size > weight_limit - weight_bytes) { return NULL; }
    struct soc_accel_alloc a = { .size = size, .flags = flags };
    if (ioctl(fd, SOC_ACCEL_IOC_ALLOC, &a) < 0) { return NULL; }
    if (a.size < size || a.dma_addr >= SOC_ACCEL_DDR_TOP || a.size > SOC_ACCEL_DDR_TOP - a.dma_addr) { return NULL; }
    void * p = mmap(NULL, a.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) a.mmap_offset);
    if (p == MAP_FAILED) { return NULL; }
    struct buffer * b = &buffers[n_buffers++];
    *b = (struct buffer) { p, (uint32_t) a.dma_addr, a.size, 0 };
    if (n_buffers > FIRST_WEIGHT) { weight_bytes += a.size; }
    return b;
}
// One job: the registers, AP_START (job_start), then a poll on AP_CTRL (job_wait): a spin with no sleep and no I/O
// (one CPU in MRD mode: anything else that runs adds straight to the job's time), or with yield, sched_yield() between
// reads. t_regs/t_poll: the timer rows to charge. One job at a time.
static struct { uint64_t deadline, since; int t_poll; enum poll_mode mode; bool armed; } job;
static void irq_arm(void) {
    const uint32_t isr = rd(SOC_ACCEL_ISR);
    if (isr) { wr(SOC_ACCEL_ISR, isr); } // toggle on write: clears the bits that are set
    const uint32_t one = 1;
    job.armed = write(uio_fd, &one, sizeof(one)) == (ssize_t) sizeof(one);
}
static void job_start(uint32_t rows, uint32_t cols, uint32_t w, uint32_t a, uint32_t r, uint32_t vecs, uint32_t flags,
                      uint64_t timeout_ns, int t_regs, int t_poll, enum poll_mode mode) {
    uint64_t since = timing ? counter() : 0;
    if (mode == POLL_IRQ) { irq_arm(); }
    wr(SOC_ACCEL_ROWS, rows); wr(SOC_ACCEL_COLS, cols); wr(SOC_ACCEL_VECS, vecs);
    wr(SOC_ACCEL_W_ADDR, w); wr(SOC_ACCEL_ACT_ADDR, a); wr(SOC_ACCEL_RES_ADDR, r);
    wr(SOC_ACCEL_FLAGS, flags); wr(SOC_ACCEL_CT_ADDR, 0); wr(SOC_ACCEL_CT_LEN, 0);
    barrier();
    wr(SOC_ACCEL_AP_CTRL, SOC_ACCEL_AP_START);
    T_MARK(t_regs, since);
    job.deadline = now_ns() + timeout_ns;
    job.since    = since;
    job.t_poll   = t_poll;
    job.mode     = mode;
}
static int job_wait(void) {
    const uint64_t w0 = timing ? counter() : 0;
    for (;;) {
        // The clock before the status: a timeout then always rests on a status read after the deadline.
        // Read the other way round, a thread descheduled between the two (one core in MRD mode, sharing it
        // with the server's other threads) wakes past the deadline and fails a job that finished meanwhile.
        const uint64_t t = now_ns();
        if (SOC_ACCEL_JOB_FINISHED(rd(SOC_ACCEL_AP_CTRL))) { break; }
        if (t >= job.deadline) {
            fprintf(stderr, "soc_accel: job timeout; device disabled\n");
            timeouts++;
            failed = true;
            return -1;
        }
        n_reads++;
        switch (job.mode) {
            case POLL_SPIN: break;
            case POLL_YIELD: sched_yield(); n_yields++; break;
            case POLL_PACE: {
                const uint64_t next = counter() + poll_ticks;
                while (counter() < next) { }
                break;
            }
            case POLL_IRQ: {
                if (!job.armed) { irq_arm(); }
                const uint64_t left_ms = (job.deadline - t) / 1000000u + 1u;
                struct pollfd p = { .fd = uio_fd, .events = POLLIN };
                if (poll(&p, 1, (int) (left_ms < 2000u ? left_ms : 2000u)) > 0) {
                    uint32_t events;
                    if (read(uio_fd, &events, sizeof(events)) == (ssize_t) sizeof(events)) { n_irqs++; }
                    job.armed = false; // the UIO handler masks the IRQ until it is re-armed
                }
                break;
            }
        }
    }
    if (timing && job.t_poll == T_ENG_POLL) { t_ticks[T_ENG_WAIT] += counter() - w0; }
    barrier();
    if (rd(SOC_ACCEL_AP_RETURN) != SOC_ACCEL_OK) {
        fprintf(stderr, "soc_accel: hardware error %u; device disabled\n", rd(SOC_ACCEL_AP_RETURN));
        errors++;
        failed = true;
        return -1;
    }
    uint64_t since = job.since;
    T_MARK(job.t_poll, since);
    return 0;
}
static int run_job(uint32_t rows, uint32_t cols, uint32_t w, uint32_t a, uint32_t r, uint32_t vecs, uint32_t flags,
                   uint64_t timeout_ns, int t_regs, int t_poll) {
    if (failed) { return -1; }
    job_start(rows, cols, w, a, r, vecs, flags, timeout_ns, t_regs, t_poll, POLL_SPIN);
    return job_wait();
}
static int submit_vectors(uint32_t rows, uint32_t cols, uint32_t w, uint32_t a, uint32_t r, uint32_t vecs) {
    if (run_job(rows, cols, w, a, r, vecs, 0, soc_accel_timeout_ns(rows, cols, vecs), T_REGS, T_POLL)) { return -1; }
    if (rows) { jobs++; }
    return 0;
}
static int submit(uint32_t rows, uint32_t cols, uint32_t w, uint32_t a, uint32_t r) {
    return submit_vectors(rows, cols, w, a, r, 1);
}
int soc_accel_dev_init(void) {
    init_error[0] = '\0';
    const char * limit = getenv("SOC_ACCEL_ARENA_MB");
    if (limit) {
        char * end;
        unsigned long long mb = strtoull(limit, &end, 10);
        if (end == limit || *end || mb > SIZE_MAX / (1u << 20)) {
            snprintf(init_error, sizeof(init_error), "invalid SOC_ACCEL_ARENA_MB");
            return -1;
        }
        weight_limit = (size_t) mb << 20;
    }
    const char * path = getenv("SOC_ACCEL_DEVICE");
    fd = open(path && *path ? path : SOC_ACCEL_DEVICE, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        snprintf(init_error, sizeof(init_error), "open %s: %s", path && *path ? path : SOC_ACCEL_DEVICE, strerror(errno));
        return -1;
    }
    const char * poll = getenv("SOC_ACCEL_POLL");
    for (int m = 0; poll && m < 4; m++) {
        if (!strcmp(poll, poll_names[m])) { poll_mode = (enum poll_mode) m; }
    }
    const char * pns = getenv("SOC_ACCEL_POLL_NS");
    if (pns && *pns) { poll_ns = strtoull(pns, NULL, 10); }
    poll_ticks = poll_ns * counter_hz() / 1000000000ull;
    struct soc_accel_info info;
    if (ioctl(fd, SOC_ACCEL_IOC_INFO, &info) < 0) {
        snprintf(init_error, sizeof(init_error), "driver INFO: %s", strerror(errno));
        goto fail;
    }
    if (info.version != SOC_ACCEL_UAPI_VERSION || info.reg_size < SOC_ACCEL_MAP_SIZE) {
        snprintf(init_error, sizeof(init_error), "unsupported driver ABI %u or register window size %llu", info.version, (unsigned long long) info.reg_size);
        goto fail;
    }
    void * p = mmap(NULL, SOC_ACCEL_MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) SOC_ACCEL_MMAP_REGS);
    if (p == MAP_FAILED) {
        snprintf(init_error, sizeof(init_error), "register mmap: %s", strerror(errno));
        goto fail;
    }
    reg_mapping = p;
    regs = p;
    const uint64_t deadline = now_ns() + SOC_ACCEL_STARTUP_WAIT_NS;
    for (;;) {
        const uint64_t t = now_ns(); // the clock before the status, as in submit_vectors()
        if (SOC_ACCEL_JOB_FINISHED(rd(SOC_ACCEL_AP_CTRL))) { break; }
        if (t >= deadline) {
            snprintf(init_error, sizeof(init_error), "device still busy after startup wait");
            goto fail;
        }
    }
    wr(SOC_ACCEL_GIE, 0);
    wr(SOC_ACCEL_IER, 0);
    if (submit(0, 32, 0, 0, 0)) {
        snprintf(init_error, sizeof(init_error), "probe job failed or timed out");
        goto fail;
    }
    // The major first: HW_CAPS bits 4:1 are NACC on v2 and hold the ENGINE bit on v3 (INTERFACE.md 11.1).
    const uint32_t version = rd(SOC_ACCEL_HW_VERSION), caps = rd(SOC_ACCEL_HW_CAPS);
    if (version == SOC_V3_VERSION) {
        v3_design = SOC_V3_CAP_DESIGN(caps);
        v3_engine = (caps & SOC_V3_CAP_ENGINE) != 0;
        if (v3_design < SOC_V3_DESIGN_A16Q4 || v3_design > SOC_V3_DESIGN_A8Q8) {
            snprintf(init_error, sizeof(init_error), "unknown v3 design code %u (HW_CAPS=0x%08x)", v3_design, caps);
            v3_design = 0;
            goto fail;
        }
    } else if (version != SOC_ACCEL_VERSION ||
        SOC_ACCEL_CAP_NACC_LOG2(caps) != SOC_ACCEL_NACC_LOG2 ||
        SOC_ACCEL_CAP_MAX_BLOCKS(caps) < SOC_ACCEL_MAX_BLOCKS ||
        SOC_ACCEL_CAP_MAX_VECS(caps) == 0) {
        snprintf(init_error, sizeof(init_error), "unsupported HW_VERSION=0x%08x HW_CAPS=0x%08x", rd(SOC_ACCEL_HW_VERSION), rd(SOC_ACCEL_HW_CAPS));
        goto fail;
    }
    // max_vecs <= SOC_ACCEL_MAX_VECS, and soc_accel_job_fits() keeps results within SOC_ACCEL_IO_BYTES.
    if (!alloc_buffer(SOC_ACCEL_ACT_BYTES, 0) || !alloc_buffer(SOC_ACCEL_IO_BYTES, SOC_ACCEL_ALLOC_CACHEABLE)) {
        snprintf(init_error, sizeof(init_error), "cannot allocate or map the activation and result buffers");
        goto fail;
    }
    max_vecs = SOC_ACCEL_CAP_MAX_VECS(rd(SOC_ACCEL_HW_CAPS));
    if (max_vecs > SOC_ACCEL_MAX_VECS) { max_vecs = SOC_ACCEL_MAX_VECS; }
    // After the probe job, so the timers hold only real jobs.
    const char * timers = getenv("SOC_ACCEL_TIMERS");
    timing = timers && !strcmp(timers, "1");
    atexit(cleanup);
    ggml_backend_cpu_set_invalidation_callback(invalidate);
    return 0;
fail:
    v3_design = 0;
    v3_engine = false;
    while (n_buffers) { n_buffers--; munmap(buffers[n_buffers].cpu, buffers[n_buffers].size); }
    if (reg_mapping) { munmap(reg_mapping, SOC_ACCEL_MAP_SIZE); reg_mapping = NULL; regs = NULL; }
    close(fd); fd = -1;
    return -1;
}
static int reject(const void * w) {
    if (n_rejected < sizeof(rejected) / sizeof(rejected[0])) { rejected[n_rejected++] = w; }
    skipped_tensors++;
    return -1;
}
int soc_accel_dev_prepare(const void * w, size_t stride, int64_t rows, int64_t cols) {
    if (fd < 0 || failed || v3_design || cols <= 0 || cols > SOC_ACCEL_MAX_COLS || cols % SOC_ACCEL_BLOCK || rows <= 0) { return -1; }
    for (struct piece * p = pieces; p; p = p->next) {
        if (p->source == w && p->stride == stride && p->cols == cols) { return 0; }
    }
    for (size_t i = 0; i < n_rejected; i++) { if (rejected[i] == w) { return -1; } }
    for (int64_t r = 0; r < rows; r++) {
        const soc_q8_0_block * blocks = (const soc_q8_0_block *) ((const char *) w + r * stride);
        for (int64_t b = 0; b < cols / 32; b++) {
            if ((blocks[b].d & 0x7c00u) == 0x7c00u) { return reject(w); }
        }
    }
    size_t rb = SOC_ACCEL_RECORD_BYTES(cols);
    uint64_t started = now_ns();
    unsigned char record[SOC_ACCEL_MAX_RECORD_BYTES];
    int64_t row = 0;
    struct piece * added = NULL;
    while (row < rows) {
        struct buffer * b = NULL;
        for (unsigned i = FIRST_WEIGHT; i < n_buffers; i++) {
            if (buffers[i].size - buffers[i].used >= rb) { b = &buffers[i]; break; }
        }
        if (!b || b->size - b->used < rb) {
            b = NULL;
            size_t requested = (uint64_t) rows * rb > (128u << 20) ? (256u << 20) : (128u << 20);
            for (size_t size = requested; size >= (4u << 20); size /= 2) {
                b = alloc_buffer(size, 0);
                if (b) { break; }
            }
        }
        if (!b) { goto fail; }
        int64_t count = (int64_t) ((b->size - b->used) / rb);
        if (count > rows - row) { count = rows - row; }
        struct piece * p = calloc(1, sizeof(*p));
        if (!p) { goto fail; }
        *p = (struct piece) { (const char *) w + row * stride, stride, count, cols, b, b->used, added };
        added = p;
        for (int64_t i = 0; i < count; i++) {
            soc_gemv_pack_row((uint32_t) cols, (const soc_q8_0_block *) ((const char *) p->source + i * stride), record);
            memcpy(b->cpu + b->used + i * rb, record, rb);
        }
        b->used += count * rb;
        row += count;
    }
    while (added) { struct piece * next = added->next; added->next = pieces; pieces = added; added = next; }
    repack_ns += now_ns() - started;
    packed_tensors++;
    return 0;
fail:
    while (added) {
        struct piece * next = added->next;
        added->buffer->used = added->offset;
        free(added);
        added = next;
    }
    return reject(w);
}
int soc_accel_dev_batch(const void * w, size_t stride, int64_t rows, int64_t cols, const void * act, size_t act_stride,
                        float * out, size_t out_stride, uint32_t vecs) {
    if (v3_design) { return 1; } // shortcut: no standalone v3 GEMV jobs yet (#31 step 4); the CPU runs them
    if (fd < 0 || failed || !vecs || cols <= 0 || cols > SOC_ACCEL_MAX_COLS || cols % 32 || rows <= 0 || rows > SOC_ACCEL_MAX_ROWS) { return -1; }
    const uint64_t start = timing ? counter() : 0;
    uint64_t since = start;
    t_calls++;
    for (uint32_t v = 0; v < vecs; v++) {
        const soc_q8_0_block * blocks = (const soc_q8_0_block *) ((const char *) act + v * act_stride);
        for (int64_t b = 0; b < cols / 32; b++) {
            if ((blocks[b].d & 0x7c00u) == 0x7c00u) { return 1; }
        }
    }
    T_MARK(T_NAN, since);
    struct buffer * io = &buffers[0], * res = &buffers[1];
    size_t rb = SOC_ACCEL_RECORD_BYTES(cols);
    unsigned char record[SOC_ACCEL_MAX_RECORD_BYTES];
    for (int64_t row = 0; row < rows;) {
        struct piece * p;
        for (p = pieces; p; p = p->next) {
            if (p->source == (const char *) w + row * stride && p->stride == stride && p->cols == cols) { break; }
        }
        T_MARK(T_LOOKUP, since);
        if (!p) { return 1; }
        int64_t piece_rows = p->rows < rows - row ? p->rows : rows - row;
        uint32_t batch = vecs < max_vecs ? vecs : max_vecs;
        while (batch > 1 && !soc_accel_job_fits((uint32_t) piece_rows, cols, batch)) { batch--; }
        for (uint32_t v = 0; v < vecs;) {
            uint32_t nv = vecs - v < batch ? vecs - v : batch;
            for (uint32_t i = 0; i < nv; i++) {
                soc_gemv_pack_row((uint32_t) cols, (const soc_q8_0_block *) ((const char *) act + (v + i) * act_stride), record);
                memcpy(io->cpu + i * rb, record, rb);
            }
            uint32_t split_rows = (uint32_t) piece_rows;
            while (!soc_accel_job_fits(split_rows, cols, nv)) { split_rows = (split_rows + 1) / 2; }
            T_MARK(T_PACK, since);
            for (int64_t first = 0; first < piece_rows;) {
                uint32_t count = (uint32_t) (piece_rows - first);
                if (count > split_rows) { count = split_rows; }
                if (submit_vectors(count, cols, p->buffer->bus + p->offset + first * rb, io->bus, res->bus, nv)) { return -1; }
                if (timing) { since = counter(); } // submit_vectors timed itself
                // The CPU never writes the result buffer, so it holds no dirty line to clean before the job;
                // drop the clean lines it fetched before or during the job (INTERFACE.md 6.3).
                soc_accel_civac(res->cpu, SOC_ACCEL_RESULTS_BYTES(count, nv));
                T_MARK(T_CIVAC, since);
                for (uint32_t i = 0; i < nv; i++) {
                    memcpy((char *) out + (v + i) * out_stride + (row + first) * sizeof(float),
                           res->cpu + i * SOC_ACCEL_RESULT_BYTES(count), count * sizeof(float));
                }
                T_MARK(T_COPY, since);
                first += count;
            }
            v += nv;
        }
        row += piece_rows;
    }
    if (timing) { t_ticks[T_TOTAL] += counter() - start; }
    return 0;
}
int soc_accel_dev_gemv(const void * w, size_t stride, int64_t rows, int64_t cols, const void * act, float * out) {
    return soc_accel_dev_batch(w, stride, rows, cols, act, 0, out, 0, 1);
}
// #119: PYNQ's UIO node for the register window (name "fabric", map0 at 0xA0000000), which holds pl_ps_irq0.
static int irq_open(void) {
    DIR * d = opendir("/sys/class/uio");
    char dev[300] = "";
    for (struct dirent * e; d && (e = readdir(d)) != NULL;) {
        if (strncmp(e->d_name, "uio", 3)) { continue; }
        char path[300], name[64] = "", addr[64] = "";
        snprintf(path, sizeof(path), "/sys/class/uio/%s/name", e->d_name);
        FILE * f = fopen(path, "r");
        if (f) { if (!fgets(name, sizeof(name), f)) { name[0] = 0; } fclose(f); }
        snprintf(path, sizeof(path), "/sys/class/uio/%s/maps/map0/addr", e->d_name);
        f = fopen(path, "r");
        if (f) { if (!fgets(addr, sizeof(addr), f)) { addr[0] = 0; } fclose(f); }
        if (!strncmp(name, "fabric", 6) && strtoull(addr, NULL, 16) == 0xa0000000ull) {
            snprintf(dev, sizeof(dev), "/dev/%s", e->d_name);
            break;
        }
    }
    if (d) { closedir(d); }
    if (!dev[0]) { fprintf(stderr, "soc_accel: SOC_ACCEL_POLL=irq: no UIO node \"fabric\" at 0xa0000000; polling (spin)\n"); return -1; }
    uio_fd = open(dev, O_RDWR | O_CLOEXEC);
    if (uio_fd < 0) { fprintf(stderr, "soc_accel: SOC_ACCEL_POLL=irq: open %s: %s; polling (spin)\n", dev, strerror(errno)); return -1; }
    wr(SOC_ACCEL_IER, SOC_ACCEL_IRQ_DONE);
    wr(SOC_ACCEL_GIE, 1);
    fprintf(stderr, "soc_accel: token job completion by interrupt through %s\n", dev);
    return 0;
}
uint32_t soc_accel_dev_v3_design(void) { return fd >= 0 && !failed && v3_engine ? v3_design : 0; }
int soc_accel_dev_engine_load(const void * image, uint32_t bytes, uint32_t layers, uint32_t vocab) {
    if (!soc_accel_dev_v3_design() || eng_image || !bytes || vocab > SOC_V3_VOCAB) { return -1; }
    // The image and KV cache uncached (the engine reads them, the CPU never does); the logits cacheable (#77).
    eng_image  = alloc_buffer(bytes, 0);
    eng_kv     = eng_image ? alloc_buffer(SOC_V3_KV_BYTES, 0) : NULL;
    eng_logits = eng_kv ? alloc_buffer(SOC_V3_LOGITS_BYTES, SOC_ACCEL_ALLOC_CACHEABLE) : NULL;
    if (!eng_logits) {
        snprintf(init_error, sizeof(init_error), "cannot allocate the engine's image, KV cache or logits");
        eng_image = eng_kv = NULL; // shortcut: the driver frees them at exit
        return -1;
    }
    memcpy(eng_image->cpu, image, bytes);
    barrier();
    eng_bytes = bytes, eng_layers = layers, eng_vocab = vocab;
    if (poll_mode == POLL_IRQ && irq_open() != 0) { poll_mode = POLL_SPIN; }
    return 0;
}
// #119: the token job, asynchronous. _start writes the registers and returns while the engine runs; _finish polls
// until it is done and converts the logits into the out given to _start. A _start with a job outstanding finishes it
// first. soc_accel_dev_engine_token is both.
int soc_accel_dev_engine_token_start(uint32_t token, uint32_t pos, float * out) {
    if (eng_job.pending && soc_accel_dev_engine_token_finish(NULL) != 0) { return -1; }
    if (!eng_image || failed) { return -1; }
    eng_job.unconverted = false;
    eng_job.start = timing ? counter() : 0;
    job_start(token, pos, eng_image->bus, eng_kv->bus, eng_logits->bus, 1, SOC_V3_FLAG_TOKEN,
              soc_v3_token_timeout_ns(eng_bytes, eng_layers, pos), T_ENG_REGS, T_ENG_POLL, poll_mode);
    eng_job.pending = true;
    eng_job.out     = out;
    return 0;
}
bool soc_accel_dev_engine_pending(void) { return eng_job.pending; }
int soc_accel_dev_engine_token(uint32_t token, uint32_t pos, float * out) {
    return soc_accel_dev_engine_token_start(token, pos, out) != 0 ? -1 : soc_accel_dev_engine_token_finish(NULL);
}

// #119: the finished job's logits from eng_logits into out as F32, once, bit for bit soc_v3_logit_to_f32.
static void eng_convert_logits(float * out, int32_t * greedy) {
    uint64_t since = timing ? counter() : 0;
    // Drop the clean lines of the logits fetched before or during the job (INTERFACE.md 6.3, 11.8).
    soc_accel_civac(eng_logits->cpu, (uint64_t) eng_vocab * 4u);
    T_MARK(T_ENG_CIVAC, since);
    const int32_t * v = (const int32_t *) (const void *) eng_logits->cpu;
    uint32_t i = 0;
    int32_t best = -1;
    float best_value = -INFINITY;
#if defined(__aarch64__)
    // scvtf with 19 fraction bits rounds v x 2^-19 once, to nearest: soc_v3_logit_to_f32 bit for bit, 4 at a time
    if (greedy && eng_vocab >= 4) {
        const uint32x4_t lanes = { 0, 1, 2, 3 };
        uint32x4_t indices = lanes;
        uint32x4_t winners = lanes;
        float32x4_t maxima = vdupq_n_f32(-INFINITY);
        for (; i + 4 <= eng_vocab; i += 4) {
            const float32x4_t values = vcvtq_n_f32_s32(vld1q_s32(v + i), SOC_V3_LOGIT_FRAC);
            vst1q_f32(out + i, values);
            winners = vbslq_u32(vcgtq_f32(values, maxima), indices, winners);
            maxima = vmaxq_f32(values, maxima);
            indices = vaddq_u32(indices, vdupq_n_u32(4));
        }
        // Compare after rounding, then take the first index among tied lanes.
        best_value = vmaxvq_f32(maxima);
        best = (int32_t) vminvq_u32(vbslq_u32(vceqq_f32(maxima, vdupq_n_f32(best_value)), winners, vdupq_n_u32(UINT32_MAX)));
    } else {
        for (; i + 4 <= eng_vocab; i += 4) { vst1q_f32(out + i, vcvtq_n_f32_s32(vld1q_s32(v + i), SOC_V3_LOGIT_FRAC)); }
    }
#endif
    if (greedy) {
        for (; i < eng_vocab; i++) {
            out[i] = soc_v3_logit_to_f32(v[i]);
            if (out[i] > best_value) { best = (int32_t) i; best_value = out[i]; }
        }
        *greedy = best;
    } else {
        for (; i < eng_vocab; i++) { out[i] = soc_v3_logit_to_f32(v[i]); }
    }
    T_MARK(T_ENG_CONVERT, since);
}

int soc_accel_dev_engine_token_finish(int32_t * greedy) {
    if (greedy) { *greedy = -1; }
    if (!eng_job.pending) { return 0; }
    eng_job.pending     = false;
    float * const out   = eng_job.out;
    const uint64_t start = eng_job.start;
    if (job_wait()) { return -1; }
    eng_jobs++;
    eng_job.unconverted = out == NULL;
    if (out) { eng_convert_logits(out, greedy); }
    if (timing) { t_ticks[T_ENG_TOTAL] += counter() - start; }
    return 0;
}
// #119: where the outstanding (or last finished, unconverted) token job's logits go: recorded while it runs, converted
// from eng_logits at once if it has finished without an out.
// Its callers (the engine's set_out, from the prefetch adopt path and from decode right after token_begin) run while the
// job is pending, so the second branch is only there in case: it converts a finished job's logits the same way.
int soc_accel_dev_engine_set_out(float * out) {
    if (eng_job.pending) { eng_job.out = out; return 0; }
    if (!eng_job.unconverted || !out) { return 0; }
    eng_job.unconverted = false;
    eng_convert_logits(out, NULL);
    return 0;
}
#else
const char * soc_accel_dev_error(void) { return "device backend requires Linux"; }
int soc_accel_dev_batch(const void * w, size_t s, int64_t r, int64_t n, const void * a, size_t as, float * o, size_t os, uint32_t v) {
    (void) w; (void) s; (void) r; (void) n; (void) a; (void) as; (void) o; (void) os; (void) v; return -1;
}
int soc_accel_dev_init(void) { return -1; }
int soc_accel_dev_prepare(const void * w, size_t s, int64_t r, int64_t n) { (void) w; (void) s; (void) r; (void) n; return -1; }
int soc_accel_dev_gemv(const void * w, size_t s, int64_t r, int64_t n, const void * a, float * o) {
    (void) w; (void) s; (void) r; (void) n; (void) a; (void) o; return -1;
}
uint32_t soc_accel_dev_v3_design(void) { return 0; }
int soc_accel_dev_engine_load(const void * i, uint32_t b, uint32_t l, uint32_t v) { (void) i; (void) b; (void) l; (void) v; return -1; }
int soc_accel_dev_engine_token(uint32_t t, uint32_t p, float * o) { (void) t; (void) p; (void) o; return -1; }
int soc_accel_dev_engine_token_start(uint32_t t, uint32_t p, float * o) { (void) t; (void) p; (void) o; return -1; }
int soc_accel_dev_engine_token_finish(int32_t * greedy) { if (greedy) { *greedy = -1; } return 0; }
int soc_accel_dev_engine_set_out(float * o) { (void) o; return 0; }
bool soc_accel_dev_engine_pending(void) { return false; }
#endif
