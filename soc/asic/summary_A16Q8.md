# A16Q8: ASIC estimate (#27)

NanGate45 logic (Genus) at 4 ns, memories by CACTI (ITRS low-power), ROMs as logic (NanGate45); 28 nm scaled (logic x 0.39-0.5, memories from CACTI 32 nm x 0.77-0.85).

| | 45 nm | 28 nm (ideal scaling) | 28 nm (a real node's gain) | MRD |
| --- | ---: | ---: | ---: | ---: |
| Area | 0.946 mm² | **0.369 mm²** | 0.448 mm² | ≤ 0.5 mm² |
| Timing at 4 ns | slack 270 ps | | | |
| Power (SAIF of 661370 cycles of real token jobs) | 75.7 mW: logic 54.9 (leakage 8.6, internal 38.1, switching 8.3), memories 8.1 dynamic + 12.6 leakage | **43.5 mW** (dynamic x 0.41, leakage as 45 nm) | | < 100 mW |
| Energy per token (2 tokens, 2645 us at 4 ns) | 100.1 uJ | **57.6 uJ** | | |

| Block | Group | 45 nm (mm²) | 28 nm, ideal (mm²) | 28 nm, real gain (mm²) | Share | Power, 45 nm (mW) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AXI burst buffers | Scratchpad RAM | 0.1326 | 0.0519 | 0.0573 | 14.0% | 8.67 |
| GEMV reader, writer and FIFOs | GEMV core | 0.1324 | 0.0516 | 0.0662 | 14.0% | 22.75 |
| Attention | Engine logic | 0.1206 | 0.0470 | 0.0603 | 12.7% | 15.17 |
| RoPE sine/cosine ROM | ROM tables | 0.1094 | 0.0427 | 0.0547 | 11.6% | 3.54 |
| Engine vectors and staging | Scratchpad RAM | 0.1089 | 0.0425 | 0.0470 | 11.5% | 3.08 |
| Attention buffers | Scratchpad RAM | 0.1051 | 0.0410 | 0.0452 | 11.1% | 2.54 |
| RMSNorm | Engine logic | 0.0484 | 0.0189 | 0.0242 | 5.1% | 4.34 |
| Engine control, vectors and residuals | Engine logic | 0.0461 | 0.0180 | 0.0230 | 4.9% | 5.95 |
| AXI master and top-level logic | Interfaces | 0.0327 | 0.0128 | 0.0163 | 3.5% | 2.16 |
| SwiGLU sigmoid ROM | ROM tables | 0.0283 | 0.0110 | 0.0142 | 3.0% | 0.87 |
| RoPE rotation | Engine logic | 0.0266 | 0.0104 | 0.0133 | 2.8% | 2.15 |
| GEMV activation and result buffers | Scratchpad RAM | 0.0178 | 0.0069 | 0.0077 | 1.9% | 1.75 |
| SwiGLU | Engine logic | 0.0177 | 0.0069 | 0.0088 | 1.9% | 1.93 |
| Attention exp2 ROM | ROM tables | 0.0106 | 0.0041 | 0.0053 | 1.1% | 0.31 |
| Model header checks | Engine logic | 0.0091 | 0.0035 | 0.0045 | 1.0% | 0.50 |
| Small ROMs | ROM tables | 0.0003 | 0.0001 | 0.0001 | 0.0% | 0.00 |
