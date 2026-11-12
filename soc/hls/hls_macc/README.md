# soc/hls/hls_macc/

The course tutorial's multiply-accumulate example, used to prove the tool flow and the board
before our own IP exists (#6), and as the bitstream for the first CPU-only submission (#5).

`hls_macc.c`, `hls_macc.h` and `hls_macc_test.c` are unmodified copies from
[gerstl/Board_demo](https://github.com/gerstl/Board_demo) commit `acec4a5`. The board-side driver
and example application stay in that repository (`board_app/`).

Build, from the repository root:

```sh
source /usr/local/packages/Xilinx_2022.2/Vitis_HLS/2022.2/settings64.sh
vitis_hls -f soc/hls/hls_macc/run_hls.tcl -l logs/hls_macc_hls.log
source /usr/local/packages/Xilinx_2022.2/Vivado/2022.2/settings64.sh
vivado -mode batch -source soc/vivado/hls_macc_bd.tcl -log logs/hls_macc_vivado.log -nojournal
```

Projects go to `/misc/scratch/$USER/soc-design/build/` (override with `SOC_BUILD`). The bitstream,
hwh, xsa and reports land in its `out/` directory. The Vivado step needs the Ultra96-V2 board
files; the header of `soc/vivado/hls_macc_bd.tcl` says how to get them.
