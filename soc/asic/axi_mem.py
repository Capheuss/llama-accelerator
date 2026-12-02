#!/usr/bin/env python3
"""The AXI masters' burst buffers, and the RAM-based stream FIFOs' arrays, as memories, not flip-flops (#27, #128).

  axi_mem.py <impl/verilog dir> <out dir>

Vitis HLS's m_axi adapter (soc_gemv_<bundle>_m_axi.v, one per master: gmem, and v4's gmemw) holds three large
FIFOs: the read-data buffer (outstanding reads x burst length beats), the write-data buffer (one burst), and the
write throttle's request FIFO (one burst). The FPGA builds them in block RAM and LUT RAM; Genus would build them
from flip-flops (2.4 mm² at 45 nm for 8 outstanding reads of 256 beats), where an ASIC would use SRAM. This step:

1. writes <out>/verilog/: links to every HLS file, and copies of
   - each soc_gemv_<bundle>_m_axi.v with its soc_gemv_<bundle>_m_axi_mem module (the FIFOs' RAM array) left out,
     so Genus keeps it as a black box while every FIFO's pointers and flags stay logic; and with the throttle's
     FIFO switched from a shift register to that RAM-backed form (the FIFO module builds both; same behaviour);
   - each RAM-based stream FIFO, soc_gemv_fifo_w<bits>_d<depth>_A.v, with its soc_gemv_fifo_..._A_ram module
     left out (#128: v4's 4,096-beat weight FIFO is 512 Kbit); mem_cacti.py models those arrays from the FIFO
     tables of the HLS reports;
2. writes <out>/axi_memories.json: each master's arrays, words x bits from the adapter's parameters in soc_gemv.v,
   for mem_cacti.py (two ports each: a FIFO is written and read in the same cycle). A read-only master (its write
   requests tied to 1'b0 in soc_gemv.v, as gmemw) has only its read-data buffer: its write buffers are never
   written, so an ASIC would not build them.
"""
import json
import os
import re
import sys
from typing import Any

vdir, out = sys.argv[1:3]
top = open(os.path.join(vdir, 'soc_gemv.v')).read()
bundles = re.findall(r'soc_gemv_(\w+)_m_axi\s*#\(.*?\)\s*\1_m_axi_U', top, re.S)
assert bundles and 'gmem' in bundles, 'no soc_gemv_gmem_m_axi instance in soc_gemv.v'


def params(b):
    m = re.search(r'soc_gemv_' + b + r'_m_axi\s*#\((.*?)\)\s*' + b + r'_m_axi_U\s*\((.*?)\);', top, re.S)
    assert m, f'no soc_gemv_{b}_m_axi instance'
    par = dict(re.findall(r'\.(\w+)\(\s*(\w+)\s*\)', m.group(1)))
    writes = not re.search(r'\.I_AWVALID\(\s*1\'b0\s*\)', m.group(2))

    def val(name):
        v = par[name]
        if v.isdigit():
            return int(v)
        d = re.search(r'parameter\s+' + v + r'\s*=\s*(\d+)', top)
        assert d, f'cannot resolve {name} = {v}'
        return int(d.group(1))
    return val, writes


mems: list[dict[str, Any]] = []
copies = {}
for b in bundles:
    val, writes = params(b)
    nro, mrb, mwb = val('NUM_READ_OUTSTANDING'), val('MAX_READ_BURST_LENGTH'), val('MAX_WRITE_BURST_LENGTH')
    bus, udw = val('C_M_AXI_DATA_WIDTH'), val('USER_DW')
    # soc_gemv_<b>_m_axi_mem stores DEPTH - 1 words (mem[0:DEPTH-2]); gmem's names are v3's, unprefixed
    pre = '' if b == 'gmem' else f'{b} '
    arrays = [dict(instance=f'AXI {pre}read-data buffer', words=nro * mrb - 1, bits=bus + 2)]
    if writes:
        arrays += [dict(instance=f'AXI {pre}write-data buffer', words=max(mwb * bus // udw, 1) - 1, bits=udw + udw // 8),
                   dict(instance=f'AXI {pre}write-request FIFO', words=mwb - 1, bits=bus + bus // 8 + 1)]
    for x in arrays:
        x.update(module=f'{b}_m_axi_mem', banks=1, owner=f'{b}_m_axi', ports=2, kind='RAM')
    mems += arrays
    f = f'soc_gemv_{b}_m_axi.v'
    v = open(os.path.join(vdir, f)).read()
    v2, n = re.subn(r'\nmodule soc_gemv_' + b + r'_m_axi_mem\b.*?\nendmodule[^\n]*', f'\n// soc_gemv_{b}_m_axi_mem: left out '
                    'by soc/asic/axi_mem.py, a black box (an SRAM in mem_cacti.py)', v, flags=re.S)
    assert n == 1, f'soc_gemv_{b}_m_axi_mem not found once'
    v2, n = re.subn(r'(soc_gemv_' + b + r'_m_axi_fifo #\(\n)(\s*)(\.DATA_WIDTH\s*\(DATA_WIDTH \+ DATA_WIDTH/8 \+ 1\),)',
                    r'\1\2.MEM_STYLE      ("block"),   // axi_mem.py: RAM-backed, as an ASIC would build it\n\2\3', v2)
    assert n == 1 or not writes, f"{b}: the throttle's data_fifo not found once"
    copies[f] = v2
fifos = 0
for f in sorted(os.listdir(vdir)):
    if re.fullmatch(r'soc_gemv_fifo_w\d+_d\d+_A\.v', f):
        v = open(os.path.join(vdir, f)).read()
        mod = f[:-2] + '_ram'
        v2, n = re.subn(r'\nmodule ' + mod + r'\b.*?\nendmodule[^\n]*', f'\n// {mod}: left out by soc/asic/axi_mem.py, '
                        'a black box (an SRAM in mem_cacti.py)', v, flags=re.S)
        assert n == 1, f'{mod} not found once in {f}'
        copies[f] = v2
        fifos += 1
os.makedirs(os.path.join(out, 'verilog'), exist_ok=True)
for f in os.listdir(vdir):
    dst = os.path.join(out, 'verilog', f)
    if os.path.lexists(dst):
        os.remove(dst)
    if f in copies:
        open(dst, 'w').write(copies[f])
    elif f.endswith(('.v', '.dat')):
        os.symlink(os.path.join(vdir, f), dst)
json.dump(mems, open(os.path.join(out, 'axi_memories.json'), 'w'), indent=1)
for x in mems:
    print(f"axi_mem: {x['instance']:30s} {x['words']:5d} x {x['bits']:3d} = {x['words'] * x['bits']:7d} bits")
print(f"axi_mem: masters {', '.join(bundles)}; {fifos} RAM-based stream FIFOs' arrays left out (mem_cacti.py models them)")
