# Compute timing table

`dp_accel_timing.h` contains measured Vitis HLS V3 RTL cycle counts for every
legal Q8_0 vector length (0..4096 in steps of 32). Both SystemC modules apply
`dp_accel_compute_cycles(N) * 10 ns` per row; CYCLES reports the same count.
N=0 takes 1 cycle and N=4096 takes 4611 cycles. Invalid lengths return zero
from the lookup and are rejected by the accelerator control interface.

The checked-in table is a build dependency. No HLS tools, calibration scripts
or generated measurement files are required to compile or run the submission.
Transfer delays come from TLM; this table describes computation only.
