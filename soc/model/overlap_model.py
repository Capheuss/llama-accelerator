# #125 direction 5: token-time model of the v3 A16Q4 engine for gen-L2nm and the overlap tiers (A fusions, B weight
# prefetch, C SwiGLU in the GEMV sink, D a 2x MAC). Stage latencies from HLS csynth, GEMV start-up calibrated to the
# board (650.3 us at position 0, logs/board-A16Q4-v4-longctx). Estimates only: python3 soc/model/overlap_model.py
# Token-time model for gen-L2nm on v3 A16Q4 (2 layers), cycles at 250 MHz.
# Stage latencies: HLS csynth (soc/work/hls-125-A16Q4-csynth). DDR: 3.78 GB/s = 0.945 beats/cycle (board).
r=0.945
L=2; Q=3168; G=8448; D=7776; WOUT=45056
def gaps(fuse=False, stream=False):
    """Sequence of (kind, value): ('e', cycles) element work, ('g', beats) a GEMV, ('a', cycles) attention per-position part (DDR busy)."""
    cp = 0 if fuse else 290; res = 0 if fuse else 292; conv = 593-300 if fuse else 593
    seq=[('e',1722+300)]  # header read, embedding
    for l in range(L):
        seq += [('e',res if l else 0),('e',75+1491+40),('g',Q),('e',cp),('g',Q),('e',cp),('g',Q),('e',cp),
                ('e',153+2*(conv+47)),('e',1820),('a',None),('e',conv+40),('g',Q),('e',res),
                ('e',75+1491+40),('g',G),('g',G),('e',40 if stream else 786+(1557-600 if fuse else 1557)+40),('g',D)]
    seq += [('e',res),('e',75+1491+40),('g',WOUT)]
    return seq
def run(seq,pos,start,F=0,mac=1.0):
    t=0; f=0.0
    for k,v in seq:
        if k=='e':
            t+=v; f=min(F, f+r*v) if F else 0
        elif k=='a':
            t+=80*(pos+1)  # 2 x 37 beats + softmax a position, DDR busy: no prefetch
        else:
            if not F:
                t+=start+v/min(mac,r); continue
            # consumer at rate mac from the FIFO, producer at r
            if mac<=r: t+=v/mac if False else v/r; continue
            te=f/(mac-r)  # FIFO empties
            if te*mac>=v: dt=v/mac; f=f-v+r*dt
            else: dt=te+(v-te*mac)/r; f=0
            t+=dt+40
    return t
base=run(gaps(),0,0)
start=(162575-base)/15  # calibrate the GEMV start-up so pos 0 = 650.3 us (board)
print('GEMV start-up calibrated: %.0f cycles'%start)
def us(c): return c/250
for name,seq,F,mac in [('v3 (board fit)',gaps(),0,1),
    ('A: fusions',gaps(True),0,1),
    ('B: weight prefetch, 4k-beat FIFO',gaps(),4096,1),
    ('A+B',gaps(True),4096,1),
    ('A+B+C: + stream SwiGLU into the up GEMV',gaps(True,True),4096,1),
    ('D: A+B+C with a 2x MAC, 8k FIFO',gaps(True,True),8192,2),
    ('D: ... 16k FIFO',gaps(True,True),16384,2)]:
    t0=run(seq,0,start,F,mac); t82=run(seq,82,start,F,mac)
    print('%-45s pos0 %6.1f us  pos82 %6.1f us  saving %5.1f us'%(name,us(t0),us(t82),us(run(gaps(),82,start))-us(t82)))
