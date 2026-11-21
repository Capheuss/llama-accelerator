# A16Q4: ASIC estimate (#27)

NanGate45 logic (Genus) at 4 ns, memories by CACTI (ITRS low-power), ROMs as logic (NanGate45); 28 nm scaled (logic x 0.39-0.5, memories from CACTI 32 nm x 0.77-0.85).

| | 45 nm | 28 nm (ideal scaling) | 28 nm (a real node's gain) | MRD |
| --- | ---: | ---: | ---: | ---: |
| Area | 0.943 mm² | **0.368 mm²** | 0.447 mm² | ≤ 0.5 mm² |
| Timing at 4 ns | slack 270 ps | | | |
| Power (SAIF of 400602 cycles of real token jobs) | 72.6 mW: logic 52.5 (leakage 8.5, internal 37.0, switching 7.1), memories 7.5 dynamic + 12.6 leakage | **42.2 mW** (dynamic x 0.41, leakage as 45 nm) | | < 100 mW |
| Energy per token (2 tokens, 1602 us at 4 ns) | 58.1 uJ | **33.8 uJ** | | |

| Block | Group | 45 nm (mm²) | 28 nm, ideal (mm²) | 28 nm, real gain (mm²) | Share | Power, 45 nm (mW) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AXI burst buffers | Scratchpad RAM | 0.1326 | 0.0519 | 0.0573 | 14.1% | 8.07 |
| Attention | Engine logic | 0.1206 | 0.0470 | 0.0603 | 12.8% | 15.18 |
| RoPE sine/cosine ROM | ROM tables | 0.1094 | 0.0427 | 0.0547 | 11.6% | 3.55 |
| Engine vectors and staging | Scratchpad RAM | 0.1089 | 0.0425 | 0.0470 | 11.5% | 3.17 |
| Attention buffers | Scratchpad RAM | 0.1051 | 0.0410 | 0.0452 | 11.1% | 2.56 |
| GEMV reader, writer and FIFOs | GEMV core | 0.1016 | 0.0396 | 0.0508 | 10.8% | 9.57 |
| RMSNorm | Engine logic | 0.0484 | 0.0189 | 0.0242 | 5.1% | 4.51 |
| Engine control, vectors and residuals | Engine logic | 0.0461 | 0.0180 | 0.0230 | 4.9% | 6.07 |
| AXI master and top-level logic | Interfaces | 0.0326 | 0.0127 | 0.0163 | 3.5% | 2.12 |
| SwiGLU sigmoid ROM | ROM tables | 0.0283 | 0.0110 | 0.0142 | 3.0% | 0.89 |
| GEMV datapath (MAC, scales, rounding) | GEMV core | 0.0277 | 0.0108 | 0.0138 | 2.9% | 10.20 |
| RoPE rotation | Engine logic | 0.0266 | 0.0104 | 0.0133 | 2.8% | 2.15 |
| GEMV activation and result buffers | Scratchpad RAM | 0.0178 | 0.0069 | 0.0077 | 1.9% | 1.52 |
| SwiGLU | Engine logic | 0.0177 | 0.0069 | 0.0088 | 1.9% | 2.05 |
| Attention exp2 ROM | ROM tables | 0.0106 | 0.0041 | 0.0053 | 1.1% | 0.31 |
| Model header checks | Engine logic | 0.0093 | 0.0036 | 0.0047 | 1.0% | 0.62 |
| Small ROMs | ROM tables | 0.0003 | 0.0001 | 0.0001 | 0.0% | 0.00 |
