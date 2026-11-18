/* Device layer of accel_test (#18): the board backend (accel_dev_board.c, /dev/soc_accel) or the host
 * stub (accel_dev_stub.cpp, the HLS kernel in C simulation over an emulated DDR). */
#ifndef ACCEL_DEV_H
#define ACCEL_DEV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One physically contiguous buffer: the CPU's mapping and the address the IP uses. */
typedef struct {
    uint8_t * cpu;
    uint32_t  bus;
    size_t    size;
} accel_buf;

/* Opens the device and maps the register window. 0 on success; otherwise err says why. */
int          accel_dev_open(char * err, size_t errlen);
/* Allocates a buffer of at least size bytes, mapped write-back cacheable if cacheable (#77). 0 on
 * success. */
int          accel_dev_alloc(size_t size, accel_buf * b, int cacheable);
uint32_t     accel_rd(uint32_t off);
void         accel_wr(uint32_t off, uint32_t v);
/* Orders the CPU's buffer writes before a register write that starts a job, and the job's
 * completion before the CPU reads results. */
void         accel_mb(void);
const char * accel_dev_name(void);

#ifdef __cplusplus
}
#endif

#endif /* ACCEL_DEV_H */
