# soc/tests/

On-board tests and scripts: the board mode scripts for full-speed and MRD mode (#2), the
standalone accelerator test against `golden/` (#18), and robustness tests (#35). Bring-up tests
that belong to a `sw/` component stay with it, such as the pinned memory test (#11).

Host-only tests live with the code they test. Every test prints what it ran and a clear pass or
fail, and writes its log under `logs/`.
