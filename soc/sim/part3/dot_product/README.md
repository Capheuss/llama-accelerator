# PIO accelerator

`dp_accel.h/.cpp` implements the Q8_0 dot-product SystemC module with an MMIO
input scratchpad, measured compute latency and completion status.
`zynqmp.cc` connects it to the ARM-facing HPM0 bus at `0xa1000000`.

Run `make check` from this directory for the shared native functional test
runner. QEMU/SystemC co-simulation is no longer included.

See [Part 3](../README.md) for prerequisites, build options and validation.
