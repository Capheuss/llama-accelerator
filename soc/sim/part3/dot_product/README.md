# PIO accelerator

`dp_accel.h/.cpp` implements the Q8_0 dot-product SystemC module with an MMIO
input scratchpad, measured compute latency and completion status.
`zynqmp.cc` connects it to the ARM-facing HPM0 bus at `0xa1000000`.

From this directory, `make platform` builds `bin/zynqmp`; `make check` runs
the shared functional test runner. Launch from `Lab3` with
`./launch_zynq.sh -pio` after starting QEMU in co-simulation mode.

See [Part 3](../README.md) for prerequisites, build options and validation.
