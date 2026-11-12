# soc/tests/

On-board tests and scripts: the board mode scripts for full-speed and MRD mode (#2), the
huge-page memory proof (#11), the DDR reader checksum and bandwidth test (#16), the standalone
accelerator test against `golden/` (#18), and robustness tests (#35).

Host-only tests live with the code they test. Every test prints what it ran and a clear pass or
fail, and writes its log under `logs/`.
