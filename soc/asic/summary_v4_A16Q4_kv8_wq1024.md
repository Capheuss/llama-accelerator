# v4_A16Q4_kv8_wq1024: ASIC estimate (#27)

NanGate45 logic (Genus) at 4 ns, memories by CACTI (ITRS low-power), ROMs as logic (NanGate45); 28 nm scaled (logic x 0.39-0.5, memories from CACTI 32 nm x 0.77-0.85).

| | 45 nm | 28 nm (ideal scaling) | 28 nm (a real node's gain) | MRD |
| --- | ---: | ---: | ---: | ---: |
| Area | 1.230 mm² | **0.480 mm²** | 0.578 mm² | ≤ 0.5 mm² |
| Timing at 4 ns | slack 519 ps | | | |
| Power (SAIF of 275162 cycles of real token jobs) | 88.5 mW: logic 58.3 (leakage 9.6, internal 41.7, switching 7.0), memories 15.1 dynamic + 15.1 leakage | **50.9 mW** (dynamic x 0.41, leakage as 45 nm) | | < 100 mW |
| Energy per token (2 tokens, 1101 us at 4 ns) | 48.7 uJ | **28.0 uJ** | | |

| Block | Group | 45 nm (mm²) | 28 nm, ideal (mm²) | 28 nm, real gain (mm²) | Share | Power, 45 nm (mW) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AXI burst buffers | AXI interface | 0.1898 | 0.0743 | 0.0820 | 15.4% | 9.67 |
| Attention | Engine | 0.1628 | 0.0635 | 0.0814 | 13.2% | 24.39 |
| Engine vectors and staging | Engine | 0.1449 | 0.0565 | 0.0658 | 11.8% | 2.80 |
| Attention buffers | Engine | 0.1268 | 0.0495 | 0.0554 | 10.3% | 2.52 |
| RoPE sine/cosine ROM | ROM tables | 0.1094 | 0.0427 | 0.0547 | 8.9% | 3.59 |
| Weight FIFO (v4, 1,024 beats) | GEMV core | 0.1031 | 0.0402 | 0.0444 | 8.4% | 7.54 |
| Engine control, vectors and residuals | Engine | 0.0728 | 0.0284 | 0.0364 | 5.9% | 4.73 |
| RMSNorm | Engine | 0.0586 | 0.0229 | 0.0293 | 4.8% | 4.45 |
| GEMV reader, writer and FIFOs | GEMV core | 0.0458 | 0.0179 | 0.0229 | 3.7% | 4.69 |
| AXI master and top-level logic | AXI interface | 0.0387 | 0.0151 | 0.0193 | 3.1% | 2.46 |
| GEMV sinks (q/k/v, residuals, SwiGLU, V) | Engine | 0.0341 | 0.0133 | 0.0170 | 2.8% | 3.97 |
| SwiGLU sigmoid ROM | ROM tables | 0.0283 | 0.0110 | 0.0142 | 2.3% | 1.07 |
| GEMV datapath (MAC, scales, rounding) | GEMV core | 0.0249 | 0.0097 | 0.0124 | 2.0% | 10.76 |
| A16 and A8 conversions | Engine | 0.0189 | 0.0074 | 0.0094 | 1.5% | 0.57 |
| GEMV activation and result buffers | GEMV core | 0.0178 | 0.0069 | 0.0077 | 1.4% | 1.64 |
| RoPE rotation | Engine | 0.0175 | 0.0068 | 0.0088 | 1.4% | 1.50 |
| GEMV stream FIFOs | GEMV core | 0.0145 | 0.0057 | 0.0063 | 1.2% | 1.10 |
| Attention exp2 ROM | ROM tables | 0.0106 | 0.0041 | 0.0053 | 0.9% | 0.31 |
| Model header checks | Engine | 0.0094 | 0.0037 | 0.0047 | 0.8% | 0.58 |
| Weight reader AXI master (v4) | AXI interface | 0.0006 | 0.0003 | 0.0003 | 0.1% | 0.11 |
| Small ROMs | ROM tables | 0.0004 | 0.0002 | 0.0002 | 0.0% | 0.00 |
| Weight reader (v4) and its FIFO's control | GEMV core | 0.0004 | 0.0001 | 0.0002 | 0.0% | 0.07 |
