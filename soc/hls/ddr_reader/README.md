# soc/hls/ddr_reader/

DDR read test IP for #16: what the PL can read from DDR on this board, through one HP port and
two, apart from any accelerator logic. It also proves the HP port setup after a run-time load and
the bus addresses of the driver's buffers (#64), since a wrong address gives a wrong checksum.

One job: port 0 (`gmem0`, `S_AXI_HP0_FPD`) reads `BEATS0` 16-byte beats from `ADDR0`, and at the same
time port 1 (`gmem1`, `S_AXI_HP1_FPD`) reads `BEATS1` beats from `ADDR1`. A count of 0 leaves that
port idle, so one bitstream measures both one port and two. Each port returns the 64-bit wrapping
sum and the XOR of every 64-bit word it read; `CYCLES` is the number of PL clock cycles until both
ports have their last beat. `ID` (`0xDD160001`) and `CFG` (burst length, outstanding reads) are
outputs too, valid after the first job; a job with both counts 0 touches no memory and serves
as the probe. The register map is [ddr_reader_regs.h](ddr_reader_regs.h), checked against the
generated one after every synthesis ([check_regs.c](check_regs.c)).

The cycle counter is a third dataflow process, a loop at II = 1 that counts until both readers
have sent their result. It is meaningful only in co-simulation and on the board: in C simulation
the processes run one after another.

```sh
make -C soc/hls/ddr_reader                    # C simulation (g++ and the Vitis HLS headers)
make -C soc/hls/ddr_reader hls                # Vitis HLS: csim, synthesis, co-simulation, export
# A bitstream (both ports wired: SOC_HP1=1), here burst 256 at 150 MHz:
HLS_CLOCK_NS=6.667 DDR_BURST=256 HLS_STEPS="csynth export" HLS_OUT=$S/hls-ddr-b256-150 \
SOC_HLS_TCL=soc/hls/ddr_reader/run_hls.tcl SOC_IP_REPO=$S/hls-ddr-b256-150/ddr_reader/solution1/impl/ip \
SOC_HP1=1 SOC_PL_MHZ=150 SOC_NAME=ddr_b256_150 SOC_BUILD=$S/build-ddr-b256-150 SOC_OVERLAY=$S/ddr-bits \
soc/vivado/build.sh                           # S=/misc/scratch/$USER/soc-design
```

Build variants: `DDR_BURST` (`max_read_burst_length`, beats, default 256) and `DDR_OUTSTANDING`
(`num_read_outstanding`, default 16) are compile-time, so each is its own bitstream. The board test
is [soc/tests/ddr/](../../tests/ddr/README.md).
