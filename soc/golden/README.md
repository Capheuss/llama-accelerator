# soc/golden/

C golden models for the accelerated operations (GEMV first, #10), checked against the Lab 2
part 3 scalar reference and against `ggml_vec_dot_q8_0_q8_0` on tensors dumped from the real
model. Test vectors generated from them go here too, or a script that regenerates them if they
are large.

The register header `soc_accel_regs.h` (#9) also lives here and must match `../docs/INTERFACE.md`.

Used by the HLS testbenches in `hls/` and by the HAL software backend, so a change here
affects both and needs review.
