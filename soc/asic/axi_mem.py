#!/usr/bin/env python3
"""The AXI master's burst buffers as memories, not flip-flops (#27).

  axi_mem.py <impl/verilog dir> <out dir>

Vitis HLS's m_axi adapter (soc_gemv_gmem_m_axi.v) holds three large FIFOs: the read-data buffer (outstanding
reads x burst length beats), the write-data buffer (one burst), and the write throttle's request FIFO (one
burst). The FPGA builds them in block RAM and LUT RAM; Genus would build them from flip-flops (2.4 mm² at
45 nm for 8 outstanding reads of 256 beats), where an ASIC would use SRAM. This step:

1. writes <out>/verilog/: links to every HLS file, and a copy of soc_gemv_gmem_m_axi.v with the
   soc_gemv_gmem_m_axi_mem module (the FIFOs' RAM array) left out, so Genus keeps it as a black box while
   every FIFO's pointers and flags stay logic; and with the throttle's FIFO switched from a shift register to
   that RAM-backed form (the FIFO module builds both; same behaviour);
2. writes <out>/axi_memories.json: the three arrays, words x bits from the adapter's parameters in soc_gemv.v,
   for mem_cacti.py (two ports each: a FIFO is written and read in the same cycle).
"""
import json
import os
import re
import sys
from typing import Any

vdir, out = sys.argv[1:3]
top = open(os.path.join(vdir, 'soc_gemv.v')).read()
m = re.search(r'soc_gemv_gmem_m_axi\s*#\((.*?)\)\s*gmem_m_axi_U', top, re.S)
assert m, 'no soc_gemv_gmem_m_axi instance in soc_gemv.v'
par = dict(re.findall(r'\.(\w+)\(\s*(\w+)\s*\)', m.group(1)))


def val(name):
    v = par[name]
    if v.isdigit():
        return int(v)
    d = re.search(r'parameter\s+' + v + r'\s*=\s*(\d+)', top)
    assert d, f'cannot resolve {name} = {v}'
    return int(d.group(1))


nro, mrb, mwb = val('NUM_READ_OUTSTANDING'), val('MAX_READ_BURST_LENGTH'), val('MAX_WRITE_BURST_LENGTH')
bus, udw = val('C_M_AXI_DATA_WIDTH'), val('USER_DW')
# soc_gemv_gmem_m_axi_mem stores DEPTH - 1 words (mem[0:DEPTH-2])
mems: list[dict[str, Any]] = [
    dict(instance='AXI read-data buffer', words=nro * mrb - 1, bits=bus + 2),
    dict(instance='AXI write-data buffer', words=max(mwb * bus // udw, 1) - 1, bits=udw + udw // 8),
    dict(instance='AXI write-request FIFO', words=mwb - 1, bits=bus + bus // 8 + 1),
]
for x in mems:
    x.update(module='gmem_m_axi_mem', banks=1, owner='gmem_m_axi', ports=2, kind='RAM')

src = os.path.join(vdir, 'soc_gemv_gmem_m_axi.v')
v = open(src).read()
v2, n = re.subn(r'\nmodule soc_gemv_gmem_m_axi_mem\b.*?\nendmodule[^\n]*', '\n// soc_gemv_gmem_m_axi_mem: left out by '
                'soc/asic/axi_mem.py, a black box (an SRAM in mem_cacti.py)', v, flags=re.S)
assert n == 1, 'soc_gemv_gmem_m_axi_mem not found once'
v2, n = re.subn(r'(soc_gemv_gmem_m_axi_fifo #\(\n)(\s*)(\.DATA_WIDTH\s*\(DATA_WIDTH \+ DATA_WIDTH/8 \+ 1\),)',
                r'\1\2.MEM_STYLE      ("block"),   // axi_mem.py: RAM-backed, as an ASIC would build it\n\2\3', v2)
assert n == 1, "the throttle's data_fifo not found once"
os.makedirs(os.path.join(out, 'verilog'), exist_ok=True)
for f in os.listdir(vdir):
    dst = os.path.join(out, 'verilog', f)
    if os.path.lexists(dst):
        os.remove(dst)
    if f == 'soc_gemv_gmem_m_axi.v':
        open(dst, 'w').write(v2)
    elif f.endswith(('.v', '.dat')):
        os.symlink(os.path.join(vdir, f), dst)
json.dump(mems, open(os.path.join(out, 'axi_memories.json'), 'w'), indent=1)
for x in mems:
    print(f"axi_mem: {x['instance']:24s} {x['words']:5d} x {x['bits']:3d} = {x['words'] * x['bits']:7d} bits")
print(f'axi_mem: NUM_READ_OUTSTANDING {nro}, MAX_READ_BURST_LENGTH {mrb}, MAX_WRITE_BURST_LENGTH {mwb}, bus {bus} bits')
