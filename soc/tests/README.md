# soc/tests/

On-board tests and scripts: the board mode scripts for full-speed and MRD mode (#2), the
standalone accelerator test against `golden/` (#18), and robustness tests (#35). Bring-up tests
that belong to a `sw/` component stay with it, such as the pinned memory test (#11).

Host-only tests live with the code they test. Every test prints what it ran and a clear pass or
fail, and writes its log under `logs/`.

`v4_board.sh` (#125) runs a staged directory's v4 bitstreams on the board in MRD mode: for each, the engine
sweep (`accel_board_test.sh --engine`, 512 positions) and then the HAL and `benchmark.py` through
`cpu_profile_board.sh` with `BIT` set to it. Its exit status is the tests', and its log `v4_board-<time>.log`.
