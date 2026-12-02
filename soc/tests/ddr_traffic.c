/* #119: DDR traffic per DDR controller port while a command runs, from the PS DDR AXI Performance Monitor (APMDDR,
 * 0xFD0B0000: 6 slots, the DDR controller's ports; 10 32-bit counters). Counts read and write bytes on ports 0..4:
 * 0 RPU, 1 and 2 the APU through the CCI, 3 HP0 and DisplayPort, 4 HP1 (the engine) and HP2. Port 5 (HP3, FPD DMA)
 * is not counted (10 counters). It writes only the monitor's own configuration (the metric selectors MSR_0..2 and
 * the control register CR), saves them first and restores them when it exits, also on SIGINT (Ctrl-C reaches the
 * command; ddr_traffic waits for it, then restores), SIGTERM and SIGHUP (restores, passes the signal to the command,
 * then dies of it); it does not change any traffic.
 * Register use as in UG1087's APMDDR module and the ddrtop tool (github.com/Christian-Conti/ddrtop): MSR_0..2 at
 * 0x44/0x48/0x4C (one byte a counter: slot in bits 7:5, metric in 4:0; 2 write bytes, 3 read bytes), MCR_n at
 * 0x100 + 0x10 n, CR at 0x300 (bit 0 counting, bit 16 the global clock counter).
 *   ddr_traffic [-i INTERVAL_MS] [-o OUT.csv] -- command [args]     (as root)
 * Reads the counters every INTERVAL_MS (default 200: a counter on the engine's port wraps in ~1 s at ~3.7 GB/s),
 * adds the 32-bit differences, and prints each port's read and write bytes and average rates over the command.
 * Build: $XILINX_GNU/bin/aarch64-linux-gnu-gcc --sysroot=$XILINX_GNU/aarch64-xilinx-linux -std=c11 -O2 ddr_traffic.c -o ddr_traffic
 * (XILINX_GNU as in soc/tests/accel/Makefile); cpu_profile_board.sh expects it staged next to it as ./ddr_traffic. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define APM_BASE 0xFD0B0000u
#define APM_MSR0 0x44u
#define APM_MCR0 0x100u
#define APM_CR   0x300u
#define CR_EN    (1u << 0)
#define CR_RST   (1u << 1)
#define CR_GCCEN (1u << 16)
#define CR_GCRST (1u << 17)
#define N_PORTS  5
#define N_CNT    (2 * N_PORTS)

static volatile uint32_t * apm;
static uint32_t            saved_msr[3], saved_cr;
static volatile pid_t      child;

static uint32_t rd(uint32_t off) { return apm[off / 4]; }
static void     wr(uint32_t off, uint32_t v) { apm[off / 4] = v; }
static uint32_t mcr(int n) { return rd(APM_MCR0 + 0x10u * (uint32_t) n); }

static void restore(void) {
    if (!apm) { return; }
    wr(APM_CR, (rd(APM_CR) & ~(CR_EN | CR_RST | CR_GCRST)));
    for (int i = 0; i < 3; i++) { wr(APM_MSR0 + 4u * (uint32_t) i, saved_msr[i]); }
    wr(APM_CR, saved_cr);
    apm = NULL;
}

/* SIGTERM, SIGHUP: restore the monitor (plain register writes), pass the signal on to the command, then die of it. */
static void on_signal(int sig) {
    restore();
    if (child > 0) { kill(child, sig); }
    signal(sig, SIG_DFL);
    raise(sig);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char ** argv) {
    int          interval_ms = 200;
    const char * out_path    = NULL;
    int          a           = 1;
    for (; a < argc && strcmp(argv[a], "--"); a++) {
        if (!strcmp(argv[a], "-i") && a + 1 < argc) { interval_ms = atoi(argv[++a]); }
        else if (!strcmp(argv[a], "-o") && a + 1 < argc) { out_path = argv[++a]; }
        else { fprintf(stderr, "usage: %s [-i INTERVAL_MS] [-o OUT.csv] -- command [args]\n", argv[0]); return 2; }
    }
    if (a + 1 >= argc || interval_ms < 10) { fprintf(stderr, "usage: %s [-i INTERVAL_MS] [-o OUT.csv] -- command [args]\n", argv[0]); return 2; }
    const int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("ddr_traffic: open /dev/mem (root)"); return 1; }
    void * p = mmap(NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) APM_BASE);
    close(fd);
    if (p == MAP_FAILED) { perror("ddr_traffic: mmap"); return 1; }
    apm      = (volatile uint32_t *) p;
    saved_cr = rd(APM_CR);
    for (int i = 0; i < 3; i++) { saved_msr[i] = rd(APM_MSR0 + 4u * (uint32_t) i); }
    atexit(restore);

    /* counters 2p (write bytes) and 2p + 1 (read bytes) on port p */
    uint32_t msr[3] = { 0, 0, 0 };
    for (int c = 0; c < N_CNT; c++) {
        const uint32_t port = (uint32_t) c / 2, metric = (c & 1) ? 3u : 2u;
        msr[c / 4] |= (((port & 7u) << 5) | (metric & 31u)) << (8 * (c % 4));
    }
    wr(APM_CR, (saved_cr & ~(CR_EN | CR_RST | CR_GCRST)) | CR_GCCEN); /* counting off while selecting */
    for (int i = 0; i < 3; i++) { wr(APM_MSR0 + 4u * (uint32_t) i, msr[i]); }
    uint32_t last[N_CNT];
    uint64_t total[N_CNT] = { 0 };
    for (int c = 0; c < N_CNT; c++) { last[c] = mcr(c); }
    wr(APM_CR, rd(APM_CR) | CR_EN | CR_GCCEN);
    fprintf(stderr, "ddr_traffic: MSR_0..2 0x%08x 0x%08x 0x%08x (were 0x%08x 0x%08x 0x%08x), CR 0x%08x (was 0x%08x)\n", rd(APM_MSR0),
            rd(APM_MSR0 + 4), rd(APM_MSR0 + 8), saved_msr[0], saved_msr[1], saved_msr[2], rd(APM_CR), saved_cr);

    FILE * out = out_path ? fopen(out_path, "w") : NULL;
    if (out) {
        fprintf(out, "t_s");
        for (int pt = 0; pt < N_PORTS; pt++) { fprintf(out, ",p%d_rd_bytes,p%d_wr_bytes", pt, pt); }
        fprintf(out, "\n");
    }
    const double t0  = now_s();
    const pid_t  pid = fork();
    if (pid < 0) { perror("ddr_traffic: fork"); return 1; }
    if (pid == 0) {
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        signal(SIGHUP, SIG_DFL);
        execvp(argv[a + 1], &argv[a + 1]);
        perror("ddr_traffic: exec");
        _exit(127);
    }
    child = pid;
    signal(SIGINT, SIG_IGN); /* Ctrl-C goes to the command (same process group): wait for it, then restore */
    signal(SIGTERM, on_signal);
    signal(SIGHUP, on_signal);
    int status = 0;
    for (;;) {
        const struct timespec ts = { interval_ms / 1000, (long) (interval_ms % 1000) * 1000000L };
        nanosleep(&ts, NULL);
        uint64_t d[N_CNT];
        for (int c = 0; c < N_CNT; c++) {
            const uint32_t v = mcr(c);
            d[c]             = (uint32_t) (v - last[c]);
            last[c]          = v;
            total[c] += d[c];
        }
        if (out) {
            fprintf(out, "%.3f", now_s() - t0);
            for (int pt = 0; pt < N_PORTS; pt++) { fprintf(out, ",%" PRIu64 ",%" PRIu64, d[2 * pt + 1], d[2 * pt]); }
            fprintf(out, "\n");
        }
        const pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) { break; }
    }
    const double dt = now_s() - t0;
    if (out) { fclose(out); }
    static const char * const names[N_PORTS] = { "0 RPU", "1 CCI (APU)", "2 CCI (APU)", "3 HP0/DP", "4 HP1/HP2 (engine)" };
    printf("ddr_traffic: %.2f s, command exit %d\n", dt, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    for (int pt = 0; pt < N_PORTS; pt++) {
        printf("ddr_traffic: port %-20s read %12" PRIu64 " B (%7.3f GB/s)  write %12" PRIu64 " B (%7.3f GB/s)\n", names[pt],
               total[2 * pt + 1], total[2 * pt + 1] / dt / 1e9, total[2 * pt], total[2 * pt] / dt / 1e9);
    }
    restore();
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
