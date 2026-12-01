"""#125 direction 5: token-time model of the v3 A16Q4 engine for gen-L2nm and the overlap tiers.

Tiers: A fusions, B weight prefetch, C SwiGLU in the GEMV sink, D a 2x MAC. Stage latencies are from HLS
csynth (soc/work/hls-125-A16Q4-csynth); the GEMV start-up is calibrated to the board (650.3 us at position 0,
logs/board-A16Q4-v4-longctx). Cycles at 250 MHz; DDR at 3.78 GB/s = 0.945 beats a cycle (board).
Estimates only [E]: python3 soc/model/overlap_model.py

Built and measured (soc/hls/gemv_v4/engine/README.md): A+B+C gives 564.7 us at position 0 on the board, against
this model's 546.4 us.
"""

import sys

R = 0.945  # DDR beats a cycle
LAYERS = 2
Q, G, D, WOUT = 3168, 8448, 7776, 45056  # weight beats: 288 x 288, 768 x 288, 288 x 768, the output projection


def gaps(fuse=False, stream=False):
    """The token as (kind, value): ('e', cycles) element work, ('g', beats) a GEMV, ('a', 0) attention."""
    cp = 0 if fuse else 290
    res = 0 if fuse else 292
    conv = 593 - 300 if fuse else 593
    swiglu = 40 if stream else 786 + (1557 - 600 if fuse else 1557) + 40
    seq = [('e', 1722 + 300)]  # header read, embedding
    for layer in range(LAYERS):
        seq += [('e', res if layer else 0), ('e', 75 + 1491 + 40),
                ('g', Q), ('e', cp), ('g', Q), ('e', cp), ('g', Q), ('e', cp),
                ('e', 153 + 2 * (conv + 47)), ('e', 1820), ('a', 0), ('e', conv + 40), ('g', Q), ('e', res),
                ('e', 75 + 1491 + 40), ('g', G), ('g', G), ('e', swiglu), ('g', D)]
    seq += [('e', res), ('e', 75 + 1491 + 40), ('g', WOUT)]
    return seq


def run(seq, pos, start, fifo=0, mac=1.0):
    """Cycles for one token at position pos; fifo: the weight FIFO's depth in beats (0: no prefetch)."""
    t = 0.0
    f = 0.0  # beats waiting in the FIFO
    for kind, v in seq:
        if kind == 'e':
            t += v
            f = min(fifo, f + R * v) if fifo else 0.0
        elif kind == 'a':
            t += 80 * (pos + 1)  # 2 x 37 beats + softmax a position, DDR busy: no prefetch
        elif not fifo:
            t += start + v / min(mac, R)
        elif mac <= R:
            t += v / R
        else:  # the GEMV takes beats at mac from the FIFO while the reader adds them at R
            te = f / (mac - R)  # when the FIFO runs empty
            if te * mac >= v:
                dt = v / mac
                f = f - v + R * dt
            else:
                dt = te + (v - te * mac) / R
                f = 0.0
            t += dt + 40
    return t


def main():
    start = (162575 - run(gaps(), 0, 0)) / 15  # the GEMV start-up, so that position 0 = 650.3 us (board)
    sys.stdout.write('GEMV start-up calibrated: %.0f cycles\n' % start)
    base82 = run(gaps(), 82, start) / 250
    for name, seq, fifo, mac in [('v3 (board fit)', gaps(), 0, 1),
                                 ('A: fusions', gaps(True), 0, 1),
                                 ('B: weight prefetch, 4k-beat FIFO', gaps(), 4096, 1),
                                 ('A+B', gaps(True), 4096, 1),
                                 ('A+B+C: + stream SwiGLU into the up GEMV', gaps(True, True), 4096, 1),
                                 ('D: A+B+C with a 2x MAC, 8k FIFO', gaps(True, True), 8192, 2),
                                 ('D: ... 16k FIFO', gaps(True, True), 16384, 2)]:
        t0 = run(seq, 0, start, fifo, mac) / 250
        t82 = run(seq, 82, start, fifo, mac) / 250
        sys.stdout.write('%-45s pos0 %6.1f us  pos82 %6.1f us  saving %5.1f us\n' % (name, t0, t82, base82 - t82))


if __name__ == '__main__':
    main()
