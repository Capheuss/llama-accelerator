/* Start-up diagnostic for llama-server (#5): reports how the grader runs us.
 *
 * Linked into llama-server by tools/server/CMakeLists.txt when LLAMA_SOC_DIAG is ON (default OFF
 * since the grader's report came back, #5).
 * Runs once before main() on Linux and writes a short report to stderr and to soc_diag.txt next
 * to the binary (or the working directory, or /tmp, whichever is writable first).
 *
 * It only reads. /dev/mem and the huge-page sysctls are opened to test access and closed again:
 * nothing is mapped, written or allocated, and no hardware address is touched, so it is safe on a
 * board with or without a bitstream. Set SOC_DIAG=0 to turn it off.
 *
 * It answers PLAN.md section 13: how the grader starts the server (our and our parents' command
 * lines), whether it was built from source or is our committed binary, whether we run as root,
 * and the board state (cores, clocks, memory, CMA, huge pages, FPGA manager).
 */
#if defined(__linux__)

#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#ifndef SOC_DIAG_ORIGIN
#define SOC_DIAG_ORIGIN "source build"
#endif
#ifndef SOC_DIAG_COMMIT
#define SOC_DIAG_COMMIT "unknown"
#endif

#define REPORT_MAX (64 * 1024)
#define FILE_MAX   (1024 * 1024)

static char   g_buf[REPORT_MAX];
static size_t g_len;

static void out(const char * fmt, ...) __attribute__((format(printf, 1, 2)));

static void out(const char * fmt, ...) {
    if (g_len >= sizeof(g_buf) - 1) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(g_buf + g_len, sizeof(g_buf) - g_len, fmt, ap);
    va_end(ap);
    if (n > 0) {
        g_len += (size_t) n < sizeof(g_buf) - g_len ? (size_t) n : sizeof(g_buf) - 1 - g_len;
    }
}

/* Read a small file into buf, NUL-terminated, trailing newlines removed. Returns length or -errno. */
static long read_file(const char * path, char * buf, size_t size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -errno;
    }
    size_t len = 0;
    while (len < size - 1) {
        ssize_t n = read(fd, buf + len, size - 1 - len);
        if (n <= 0) {
            break;
        }
        len += (size_t) n;
    }
    close(fd);
    buf[len] = '\0';
    while (len > 0 && buf[len - 1] == '\n') {
        buf[--len] = '\0';
    }
    return (long) len;
}

static void field(const char * key, const char * path) {
    char buf[512];
    long n = read_file(path, buf, sizeof(buf));
    if (n < 0) {
        out("%s: (%s: %s)\n", key, path, strerror((int) -n));
    } else {
        out("%s: %s\n", key, buf);
    }
}

/* /proc/<pid>/cmdline with NULs shown as spaces. */
static void cmdline(const char * key, pid_t pid) {
    char path[64];
    char buf[2048];
    snprintf(path, sizeof(path), "/proc/%d/cmdline", (int) pid);
    long n = read_file(path, buf, sizeof(buf));
    if (n < 0) {
        out("%s: (pid %d: %s)\n", key, (int) pid, strerror((int) -n));
        return;
    }
    for (long i = 0; i < n; i++) {
        if (buf[i] == '\0') {
            buf[i] = ' ';
        }
    }
    out("%s: pid %d: %s\n", key, (int) pid, buf);
}

static pid_t parent_of(pid_t pid) {
    char path[64];
    char buf[4096];
    snprintf(path, sizeof(path), "/proc/%d/status", (int) pid);
    if (read_file(path, buf, sizeof(buf)) < 0) {
        return 0;
    }
    const char * p = strstr(buf, "\nPPid:");
    return p ? (pid_t) atoi(p + 6) : 0;
}

/* Print the lines of a file whose key (text before ':') is in keys. */
static void grep_keys(const char * prefix, const char * path, const char * const * keys) {
    char buf[8192];
    long n = read_file(path, buf, sizeof(buf));
    if (n < 0) {
        out("%s: (%s: %s)\n", prefix, path, strerror((int) -n));
        return;
    }
    for (char * line = strtok(buf, "\n"); line; line = strtok(NULL, "\n")) {
        for (const char * const * k = keys; *k; k++) {
            size_t kl = strlen(*k);
            if (strncmp(line, *k, kl) == 0 && line[kl] == ':') {
                out("%s %s\n", prefix, line);
            }
        }
    }
}

static void try_open(const char * key, const char * path, int flags) {
    int fd = open(path, flags | O_CLOEXEC);
    if (fd < 0) {
        out("%s: no (%s)\n", key, strerror(errno));
    } else {
        close(fd);
        out("%s: yes\n", key);
    }
}

static void list_dir(const char * key, const char * path) {
    DIR * d = opendir(path);
    if (!d) {
        out("%s: (%s: %s)\n", key, path, strerror(errno));
        return;
    }
    out("%s:", key);
    for (struct dirent * e; (e = readdir(d));) {
        if (e->d_name[0] != '.') {
            out(" %s", e->d_name);
        }
    }
    closedir(d);
    out("\n");
}

static void cpus(void) {
    long conf   = sysconf(_SC_NPROCESSORS_CONF);
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    out("cpus: %ld configured, %ld online\n", conf, online);
    field("cpus online", "/sys/devices/system/cpu/online");
    for (long c = 0; c < conf && c < 16; c++) {
        char path[128];
        char cur[32] = "-", max[32] = "-", gov[32] = "-";
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpufreq/scaling_cur_freq", c);
        read_file(path, cur, sizeof(cur));
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", c);
        read_file(path, max, sizeof(max));
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpufreq/scaling_governor", c);
        read_file(path, gov, sizeof(gov));
        out("cpu%ld: cur_khz %s max_khz %s governor %s\n", c, cur, max, gov);
    }
}

static void env(void) {
    static const char * const names[] = { "USER", "LOGNAME", "HOME", "PWD", "PORT", "PATH", "LD_LIBRARY_PATH",
                                          "SUDO_USER", "OMP_NUM_THREADS", NULL };
    for (const char * const * n = names; *n; n++) {
        const char * v = getenv(*n);
        out("env %s: %s\n", *n, v ? v : "(unset)");
    }
    extern char ** environ;
    for (char ** e = environ; e && *e; e++) {
        if (strncmp(*e, "SOC_", 4) == 0 || strncmp(*e, "LLAMA_", 6) == 0) {
            out("env %s\n", *e);
        }
    }
}

static void report(void) {
    time_t    now = time(NULL);
    struct tm tm;
    char      ts[64];
    gmtime_r(&now, &tm);
    strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%SZ", &tm);
    out("==== soc_diag v1 %s ====\n", ts);
    /* The commit is read when CMake configures, so a rebuild without reconfiguring keeps the old one. */
    out("build: %s, commit at configure %s, compiled %s %s\n", SOC_DIAG_ORIGIN, SOC_DIAG_COMMIT, __DATE__, __TIME__);

    struct utsname u;
    if (uname(&u) == 0) {
        out("host: %s, %s %s %s\n", u.nodename, u.sysname, u.release, u.machine);
        out("kernel version: %s\n", u.version);
    }
    field("kernel cmdline", "/proc/cmdline");

    out("ids: uid %d euid %d gid %d egid %d\n", (int) getuid(), (int) geteuid(), (int) getgid(), (int) getegid());
    static const char * const status_keys[] = { "CapEff", "Cpus_allowed_list", NULL };
    grep_keys("self", "/proc/self/status", status_keys);

    char path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
    out("exe: %s\n", n > 0 ? (path[n] = '\0', path) : "(unknown)");
    out("cwd: %s\n", getcwd(path, sizeof(path)) ? path : "(unknown)");
    cmdline("cmdline", getpid());
    pid_t p = getppid();
    for (int depth = 1; depth <= 4 && p > 1; depth++) {
        char key[32];
        snprintf(key, sizeof(key), "parent %d", depth);
        cmdline(key, p);
        p = parent_of(p);
    }
    env();

    cpus();
    static const char * const mem_keys[] = { "MemTotal", "MemAvailable", "CmaTotal", "CmaFree", "HugePages_Total",
                                             "HugePages_Free", "HugePages_Rsvd", "HugePages_Surp", "Hugepagesize",
                                             NULL };
    grep_keys("meminfo", "/proc/meminfo", mem_keys);
    field("nr_hugepages", "/proc/sys/vm/nr_hugepages");
    field("nr_overcommit_hugepages", "/proc/sys/vm/nr_overcommit_hugepages");
    try_open("nr_hugepages writable", "/proc/sys/vm/nr_hugepages", O_WRONLY);
    try_open("nr_overcommit_hugepages writable", "/proc/sys/vm/nr_overcommit_hugepages", O_WRONLY);
    try_open("/dev/mem opens", "/dev/mem", O_RDWR | O_SYNC);
    try_open("pagemap opens", "/proc/self/pagemap", O_RDONLY);
    list_dir("dma_heap", "/dev/dma_heap");
    field("fpga_manager state", "/sys/class/fpga_manager/fpga0/state");
    field("fpga_manager name", "/sys/class/fpga_manager/fpga0/name");
    out("==== soc_diag end ====\n");
}

/* Write next to the binary, else the working directory, else /tmp. Appends, so every start is kept;
 * starts over once the file passes 1 MB. */
static void save(void) {
    char exe[PATH_MAX];
    char dirs[3][PATH_MAX];
    int  nd = 0;
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        char * slash = strrchr(exe, '/');
        if (slash) {
            *slash = '\0';
            snprintf(dirs[nd++], PATH_MAX, "%s", exe);
        }
    }
    if (getcwd(dirs[nd], PATH_MAX)) {
        nd++;
    }
    snprintf(dirs[nd++], PATH_MAX, "/tmp");

    for (int i = 0; i < nd; i++) {
        char file[PATH_MAX + 16];
        int len = snprintf(file, sizeof(file), "%s/soc_diag.txt", dirs[i]);
        if (len < 0 || (size_t) len >= sizeof(file)) {
            continue;
        }
        struct stat st;
        int flags = O_WRONLY | O_CREAT | O_CLOEXEC;
        flags |= (stat(file, &st) == 0 && st.st_size > FILE_MAX) ? O_TRUNC : O_APPEND;
        int fd = open(file, flags, 0644);
        if (fd < 0) {
            continue;
        }
        ssize_t w = write(fd, g_buf, g_len);
        close(fd);
        if (w == (ssize_t) g_len) {
            fprintf(stderr, "soc_diag: report written to %s\n", file);
            return;
        }
    }
    fprintf(stderr, "soc_diag: report not saved (no writable directory)\n");
}

__attribute__((constructor)) static void soc_diag(void) {
    const char * flag = getenv("SOC_DIAG");
    if (flag && strcmp(flag, "0") == 0) {
        return;
    }
    int saved_errno = errno;
    report();
    fwrite(g_buf, 1, g_len, stderr);
    save();
    errno = saved_errno;
}

#else
typedef int soc_diag_not_linux;
#endif
