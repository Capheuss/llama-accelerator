# soc/docs/

`INTERFACE.md` (#9): the contract between hardware and software. Register map, job
descriptor, weight layout, chunk table and error codes. The HLS kernel, the Vivado address
map, the register header `golden/soc_accel_regs.h` and the HAL all follow it, so it changes only by a
reviewed PR that updates every side at once.
