# soc/vivado/

`build.tcl` builds the hardware from a clean clone in batch mode: block design (Zynq UltraScale+
PS, the accelerator IP from `hls/`, AXI interconnect, HP ports, interrupts), synthesis,
implementation, bitstream, and `.hwh` export. Constraints go here too. Timing and utilization
reports are written to `logs/`; record WNS for every committed bitstream.

The generated Vivado project goes under `/misc/scratch/$USER/soc-design/` (or anywhere under
`/misc/scratch/$USER/`), never in the repository. A run copies
`llama_accel.bit` and `llama_accel.hwh` into `../overlay/`.
