// Device backend for the Lab 3 DMA accelerator stand-in (soc/sim): talks to /dev/accel_dma through the
// driver's INFO/RUN/BATCH ioctls and a shared DMA buffer. Replaced by the register backend of #19.

#include "soc_accel.h"

#ifdef __linux__

#include "ggml-impl.h"
#include "quants.h"
#include "dp_accel_dma.h" // the ABI shared with the driver and the SystemC model in soc/sim

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

_Static_assert(sizeof(block_q8_0) == 34, "Q8_0 block layout changed");
_Static_assert(ACCEL_BLOCK_SIZE == QK8_0, "Q8_0 block size changed");

static int fd = -1;
static unsigned char * buffer;

// Q8_0 block -> the driver's split layout: 32 value bytes at `values`, the FP16 scale at `scales`
static void pack(const block_q8_0 * x, int64_t n, unsigned values, unsigned scales) {
    for (int64_t b = 0; b < n / QK8_0; b++) {
        memcpy(buffer + values + b * QK8_0, x[b].qs, QK8_0);
        memcpy(buffer + scales + b * 2, &x[b].d, 2);
    }
}

// The accelerator does not handle Inf/NaN scales: refuse so the op runs on the CPU.
static bool finite_scales(const block_q8_0 * x, int64_t n) {
    for (int64_t b = 0; b < n / QK8_0; b++) {
        if ((x[b].d & 0x7c00u) == 0x7c00u) {
            return false;
        }
    }
    return true;
}

int soc_accel_dev_init(void) {
    const char * path = getenv("SOC_ACCEL_DEVICE");
    fd = open(path && *path ? path : "/dev/accel_dma", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        return -1;
    }
    struct accel_dma_info info;
    if (ioctl(fd, ACCEL_DMA_INFO, &info) < 0 || info.bytes != ACCEL_BUFFER_BYTES || !(info.features & ACCEL_DMA_FEAT_BATCH8)) {
        close(fd);
        fd = -1;
        return -1;
    }
    void * m = mmap(NULL, info.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        close(fd);
        fd = -1;
        return -1;
    }
    buffer = (unsigned char *) m;
    return 0;
}

// shortcut: one job per group of up to 8 rows with the activation repacked each time (no REUSE_Y / weight
// stream), correct but slow; the real backend (#19) streams whole matrices.
int soc_accel_dev_gemv(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out) {
    if (fd < 0 || ne00 > (int64_t) ACCEL_MAX_ELEMENTS || !finite_scales((const block_q8_0 *) act, ne00)) {
        return -1;
    }
    for (int64_t r = 0; r < rows;) {
        const unsigned grp = (unsigned) (rows - r < ACCEL_MAX_ROWS ? rows - r : ACCEL_MAX_ROWS);
        const char * wr = (const char *) w + r * w_stride;
        for (unsigned i = 0; i < grp; i++) {
            if (!finite_scales((const block_q8_0 *) (wr + i * w_stride), ne00)) {
                return -1;
            }
        }
        pack((const block_q8_0 *) act, ne00, ACCEL_BUFFER_Y, ACCEL_BUFFER_DY);
        uint32_t bits[ACCEL_MAX_ROWS];
        if (grp == 1) {
            pack((const block_q8_0 *) wr, ne00, ACCEL_BUFFER_X, ACCEL_BUFFER_DX);
            struct accel_dma_job job = { .n = (unsigned) ne00 };
            if (ioctl(fd, ACCEL_DMA_RUN, &job) < 0 || job.error) {
                return -1;
            }
            memcpy(&bits[0], buffer + ACCEL_BUFFER_OUT, 4);
            if (bits[0] != job.result_bits) {
                return -1;
            }
        } else {
            for (unsigned i = 0; i < grp; i++) {
                pack((const block_q8_0 *) (wr + i * w_stride), ne00,
                     ACCEL_BATCH_X + i * ACCEL_BATCH_X_STRIDE, ACCEL_BATCH_DX + i * ACCEL_BATCH_DX_STRIDE);
            }
            struct accel_dma_batch job = { .n = (unsigned) ne00, .rows = grp };
            if (ioctl(fd, ACCEL_DMA_BATCH, &job) < 0 || job.error) {
                return -1;
            }
            for (unsigned i = 0; i < grp; i++) {
                memcpy(&bits[i], buffer + ACCEL_BATCH_OUT + i * 4, 4);
                if (bits[i] != job.result_bits[i]) {
                    return -1;
                }
            }
        }
        memcpy(out + r, bits, grp * sizeof(float));
        r += grp;
    }
    return 0;
}

#else

int soc_accel_dev_init(void) { return -1; }
int soc_accel_dev_gemv(const void * w, size_t s, int64_t r, int64_t n, const void * a, float * o) {
    (void) w; (void) s; (void) r; (void) n; (void) a; (void) o;
    return -1;
}

#endif
