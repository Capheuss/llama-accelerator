# soc/hls/

Vitis HLS 2022.2 source for the accelerator (`xczu3eg-sbva484-1-e`): kernel C++, testbenches
against `golden/`, and a `run_hls.tcl` per kernel that runs C simulation, synthesis,
co-simulation and IP export from the command line.

HLS projects go in `soc/work/` (each `run_hls.tcl`'s default), or a `bin/` directory next to the source;
both are git-ignored. Only source, Tcl and small test data
are committed. Record which of C simulation, synthesis and co-simulation ran for every result.
