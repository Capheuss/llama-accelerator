# A16Q4: ASIC estimate (#27)

NanGate45 logic (Genus) at 4 ns, memories by CACTI (ITRS low-power), ROMs as logic (NanGate45); 28 nm scaled (logic x 0.39-0.5, memories from CACTI 32 nm x 0.77-0.85).

| | 45 nm | 28 nm (ideal scaling) | 28 nm (a real node's gain) | MRD |
| --- | ---: | ---: | ---: | ---: |
| Area | 1.135 mm² | **0.443 mm²** | 0.533 mm² | ≤ 0.5 mm² |
| Timing at 4 ns | slack 519 ps | | | |
| Power (rough: default activity; memory reads as an upper bound) | logic 201 mW + ROMs 20 mW + memory leakage 10.5 mW + memory reads ≤ 24 mW | | | < 100 mW |

| Block | Group | 45 nm (mm²) | 28 nm, ideal (mm²) | 28 nm, real gain (mm²) | Share |
| --- | --- | ---: | ---: | ---: | ---: |
| AXI burst buffers | Scratchpad RAM | 0.2718 | 0.1064 | 0.1175 | 23.9% |
| Attention | Engine logic | 0.1324 | 0.0516 | 0.0662 | 11.7% |
| GEMV reader, writer and FIFOs | GEMV core | 0.1263 | 0.0493 | 0.0632 | 11.1% |
| RoPE sine/cosine ROM | ROM tables | 0.1094 | 0.0427 | 0.0547 | 9.6% |
| Engine vectors and staging | Scratchpad RAM | 0.1089 | 0.0425 | 0.0470 | 9.6% |
| Attention buffers | Scratchpad RAM | 0.1051 | 0.0410 | 0.0452 | 9.3% |
| RMSNorm | Engine logic | 0.0500 | 0.0195 | 0.0250 | 4.4% |
| Engine control, vectors and residuals | Engine logic | 0.0496 | 0.0193 | 0.0248 | 4.4% |
| AXI master and top-level logic | Interfaces | 0.0371 | 0.0145 | 0.0186 | 3.3% |
| GEMV datapath (MAC, scales, rounding) | GEMV core | 0.0319 | 0.0124 | 0.0160 | 2.8% |
| SwiGLU sigmoid ROM | ROM tables | 0.0283 | 0.0110 | 0.0142 | 2.5% |
| RoPE rotation | Engine logic | 0.0269 | 0.0105 | 0.0134 | 2.4% |
| GEMV activation and result buffers | Scratchpad RAM | 0.0178 | 0.0069 | 0.0077 | 1.6% |
| SwiGLU | Engine logic | 0.0178 | 0.0069 | 0.0089 | 1.6% |
| Model header checks | Engine logic | 0.0110 | 0.0043 | 0.0055 | 1.0% |
| Attention exp2 ROM | ROM tables | 0.0106 | 0.0041 | 0.0053 | 0.9% |
| Small ROMs | ROM tables | 0.0003 | 0.0001 | 0.0001 | 0.0% |
