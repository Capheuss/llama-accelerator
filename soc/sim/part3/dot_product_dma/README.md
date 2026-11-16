# DMA accelerator

`dp_accel_dma.h/.cpp` implements the Q8_0 accelerator with scalar PIO/DMA and
up-to-eight-row DMA jobs. A shared activation and two FIFO-managed weight banks
overlap loading and computation. Measured compute delays remain per row.
`zynqmp_dma.cc` connects the control target to HPM0, the DMA initiator to HP0,
and completion to PL interrupt 5.

From this directory:

```sh
make driver platform   # ARM kernel module and host SystemC executable
make check             # Native functional tests for both model classes
```

Outputs are `driver/dp_accel_dma.ko` and `bin/zynqmp_dma`. The driver allocates
shared DDR and waits for interrupts;
the INFO/RUN/BATCH ABI and register map are centralized in `dp_accel_dma.h`.
The payload cap is 4096 bytes with 4 KiB boundary splitting. Descriptor writes
are cached per driver owner; barriers, completion and IRQ handling remain.
Optional activation reuse is capability-negotiated using the batch request's
existing reserved word. Zero retains the original full-load behavior, so the
ioctl layouts are unchanged. `REUSE_Y` at offset `0x48` requests the resident
Y/DY; invalid or mismatched cached activations fail before issuing DMA.
The optional weight-stream capability packs each batch contiguously and uses
4 KiB read-ahead to combine multiple rows into fewer requests. The HAL selects
it automatically when supported; existing clients keep their original layout.

See [Part 3](../README.md) for setup, launch, transfer and test commands.
