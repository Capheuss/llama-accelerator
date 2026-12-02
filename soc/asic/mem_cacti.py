#!/usr/bin/env python3
"""On-chip memory area and power of one design, with CACTI (#27 step 2).

  mem_cacti.py <HLS project dir (has soc_gemv/solution1)> <cacti build dir> <out dir> [tech_um ...]
  mem_cacti.py --modules <HLS project dir>      the memory modules' names, for syn.tcl
With AXI_MEMS=<axi_mem.py's axi_memories.json>, the AXI master's burst buffers are modeled too.

Writes <out>/memories.json (every instance, per technology) and prints a table.

Every memory instance comes from the HLS reports (words x bits x banks): their memory tables, and (#128) their
FIFO tables' RAM-based FIFOs (the ones HLS builds in block RAM, soc_gemv_fifo_w<bits>_d<depth>_A, whose array is
the module soc_gemv_fifo_w<bits>_d<depth>_A_ram; v4's 4,096-beat weight FIFO among them), each a two-port RAM
(written and read in the same cycle) of depth x bits, its pointers and flags left as logic. Each one of at least SMALL_BITS bits
is modeled by CACTI as a scratchpad RAM ("ram"): one read-write port, plus one exclusive read port where the
HLS module has a second address port; ITRS low-power cells and periphery (CELL; itrs-hp leaks about 15x
more); area-optimized; at the next power-of-two word count and byte width (CACTI needs that), its area then
scaled by real bits / modeled bits. Instances under SMALL_BITS count as flip-flops at DFF_UM2 per bit (the
standard-cell library's smallest flip-flop).

ROMs get three numbers: as SRAM (CACTI; an upper bound), as a mask ROM (the SRAM's periphery kept and its
cells shrunk to ROM_CELL_RATIO of an SRAM cell, with CACTI's own cell-area fraction eta:
area x [eta x ratio + (1 - eta)], a low and a high ratio), and as logic (rom.tcl, reported separately).

Power: leakage (subthreshold plus gate) and the dynamic read energy at one access per cycle at CLOCK_MHZ
for every instance, an upper bound on dynamic power (most of them are idle most of a token).
"""
import glob
import json
import math
import os
import re
import subprocess
import sys
from typing import Any

SMALL_BITS = 1024
CLOCK_MHZ = 250.0
CELL = os.environ.get('CELL', 'itrs-lop')
DFF_UM2 = float(os.environ.get('DFF_UM2', '4.522'))  # NanGate45 DFF_X1
ROM_CELL_RATIO = (0.20, 0.35)  # 1T NOR mask-ROM cell (25 to 40 F^2) against a 6T SRAM cell (120 to 150 F^2)


def fifo_rams(proj, f, txt, rows):
    """The RAM-based FIFOs of one report's FIFO table (BRAM_18K > 0), as two-port RAMs."""
    m = re.search(r'\* FIFO:\s*\n(.*?)\n\s*\n', txt, re.S)
    if not m:
        return
    vdir = os.path.join(proj, 'soc_gemv/solution1/impl/verilog')
    for line in m.group(1).splitlines():
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) < 8 or c[0] in ('Name', 'Total') or not c[0] or c[0].startswith('+'):
            continue
        try:
            bram, depth, bits = int(c[1]), int(c[5]), int(c[6])
        except ValueError:
            continue
        module = f'fifo_w{bits}_d{depth}_A_ram'
        if bram > 0 and os.path.exists(os.path.join(vdir, f'soc_gemv_fifo_w{bits}_d{depth}_A.v')):
            rows[(c[0], module)] = dict(instance=c[0], module=module, words=depth, bits=bits, banks=1,
                                        owner=os.path.basename(f)[:-len('_csynth.rpt')], ports=2, kind='RAM', fifo=True)


def inventory(proj):
    rows = {}
    for f in glob.glob(os.path.join(proj, 'soc_gemv/solution1/syn/report/*_csynth.rpt')):
        txt = open(f).read()
        fifo_rams(proj, f, txt, rows)
        m = re.search(r'\* Memory:\s*\n(.*?)\n\s*\n\s*\*', txt, re.S)
        if not m:
            continue
        for line in m.group(1).splitlines():
            c = [x.strip() for x in line.strip().strip('|').split('|')]
            if len(c) >= 9 and c[0] and c[0] not in ('Memory', 'Total') and not c[0].startswith('+'):
                try:
                    rows[(c[0], c[1])] = dict(instance=c[0], module=c[1], words=int(c[6]), bits=int(c[7]),
                                              banks=int(c[8]), owner=os.path.basename(f)[:-len('_csynth.rpt')])
                except ValueError:
                    pass
    return list(rows.values())


def ports(proj, module):
    v = os.path.join(proj, 'soc_gemv/solution1/impl/verilog', 'soc_gemv_' + module + '.v')
    kind = 'ROM' if '_ROM_' in module else 'RAM'
    if not os.path.exists(v):
        return 1, kind
    return max(len(set(re.findall(r'\baddress(\d+)\b', open(v).read()))), 1), kind


def pow2(x):
    return 1 << max(0, math.ceil(math.log2(x)))


def make_cfg(cacti_dir, size, block, xr, tech):
    """CACTI's own cache.cfg with keys overridden: CACTI reads its DRAM keys even for an SRAM, and crashes
    (a floating-point exception) when they are missing."""
    over = {
        '-size (bytes)': f'{size}', '-block size (bytes)': f'{block}', '-associativity': '1',
        '-read-write port': '1', '-exclusive read port': f'{xr}', '-exclusive write port': '0',
        '-technology (u)': f'{tech}', '-output/input bus width': f'{8 * block}',
        '-Data array cell type -': f'"{CELL}"', '-Data array peripheral type -': f'"{CELL}"',
        '-Tag array cell type -': f'"{CELL}"', '-Tag array peripheral type -': f'"{CELL}"',
        '-cache type': '"ram"', '-Add ECC -': '"false"', '-Core count': '1', '-Cache level (L2/L3) -': '"L2"',
        '-design objective (weight delay, dynamic power, leakage power, cycle time, area)': '0:0:0:0:100',
        '-deviate (delay, dynamic power, leakage power, cycle time, area)': '1000000:1000000:1000000:1000000:10',
        '-Optimize ED or ED^2 (ED, ED^2, NONE):': '"NONE"', '-Wire signaling (fullswing, lowswing, default) -': '"default"',
        '-Print level (DETAILED, CONCISE) -': '"DETAILED"', '-Print input parameters -': '"false"',
    }
    out = []
    for line in open(os.path.join(cacti_dir, 'cache.cfg')):
        st = line.strip()
        for k, v in over.items():
            if st.startswith(k + ' ') and not st.startswith('//'):
                line = f'{k} {v}\n'
                break
        out.append(line)
    return ''.join(out)


def num(pattern, txt):
    m = re.search(pattern, txt)
    return float(m.group(1)) if m else None


def cacti(cacti_dir, out, name, words, bits, xr, tech):
    block = max(4, pow2(max(1, math.ceil(bits / 8))))
    size = max(pow2(words) * block, 64)
    cfg = os.path.join(out, f'{name}_{tech}.cfg')
    open(cfg, 'w').write(make_cfg(cacti_dir, size, block, xr, tech))
    txt = subprocess.run(['./cacti', '-infile', os.path.abspath(cfg)], cwd=cacti_dir, capture_output=True, text=True).stdout
    open(cfg[:-4] + '.out', 'w').write(txt)
    hw = re.search(r'Cache height x width \(mm\):\s*([\d.]+)\s*x\s*([\d.]+)', txt)
    if not hw:
        return None
    return dict(area_mm2=float(hw.group(1)) * float(hw.group(2)),
                eta=(num(r'Area efficiency \(Memory cell area/Total area\) - ([\d.]+) %', txt) or 0.0) / 100.0,
                read_nj=num(r'Total dynamic read energy per access \(nJ\):\s*([\d.eE+-]+)', txt) or 0.0,
                leak_mw=(num(r'Total leakage power of a bank \(mW\):\s*([\d.eE+-]+)', txt) or 0.0)
                + (num(r'Total gate leakage power of a bank \(mW\):\s*([\d.eE+-]+)', txt) or 0.0),
                modeled_bits=size * 8)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--modules':
        # the memory modules' Verilog names, one a line: syn.tcl leaves exactly these out (black boxes)
        print('\n'.join(sorted({'soc_gemv_' + r['module'] for r in inventory(sys.argv[2])})))
        return
    proj, cacti_dir, out = sys.argv[1:4]
    techs = sys.argv[4:] or ['0.045', '0.032']
    os.makedirs(out, exist_ok=True)
    rows = inventory(proj)
    extra = os.environ.get('AXI_MEMS')  # axi_mem.py's AXI burst buffers, when given
    if extra:
        rows += json.load(open(extra))
    total_bits = sum(r['words'] * r['bits'] * r['banks'] for r in rows)
    print(f'{len(rows)} memory instances, {total_bits} bits; CACTI cells and periphery {CELL}')
    result: dict[str, Any]
    result = dict(cell=CELL, clock_mhz=CLOCK_MHZ, small_bits=SMALL_BITS, dff_um2=DFF_UM2,
                  rom_cell_ratio=ROM_CELL_RATIO, total_bits=total_bits, tech={})
    for tech in techs:
        nm = round(float(tech) * 1000)
        inst = []
        for r in sorted(rows, key=lambda r: -r['words'] * r['bits'] * r['banks']):
            bits = r['words'] * r['bits'] * r['banks']
            np_, kind = (r['ports'], r['kind']) if 'ports' in r else ports(proj, r['module'])
            e: dict[str, Any] = dict(r, total_bits=bits, ports=np_, kind=kind)
            if bits < SMALL_BITS:
                e.update(model='flip-flops', area_mm2=bits * DFF_UM2 * 1e-6, leak_mw=0.0, dyn_mw=0.0)
            else:
                c = cacti(cacti_dir, out, f"{r['module']}__{r['instance']}", r['words'] * r['banks'], r['bits'],
                          1 if np_ > 1 else 0, tech)
                if not c:
                    sys.exit(f"CACTI failed on {r['instance']} ({r['words']} x {r['bits']}) at {tech} um")
                s = bits / c['modeled_bits']
                # dynamic: nJ per access x CLOCK_MHZ accesses per us = mW
                e.update(model='CACTI', area_mm2=c['area_mm2'] * s, eta=c['eta'], leak_mw=c['leak_mw'] * s,
                         dyn_mw=c['read_nj'] * CLOCK_MHZ)
                if kind == 'ROM':
                    e['mask_rom_mm2'] = [e['area_mm2'] * (c['eta'] * q + 1 - c['eta']) for q in ROM_CELL_RATIO]
            inst.append(e)
        sram = sum(e['area_mm2'] for e in inst)
        roms = [e for e in inst if e.get('mask_rom_mm2')]
        rom_sram = sum(e['area_mm2'] for e in roms)
        masked = [sram - rom_sram + sum(e['mask_rom_mm2'][k] for e in roms) for k in (0, 1)]
        result['tech'][str(nm)] = dict(instances=inst, area_mm2_roms_as_sram=sram, area_mm2_roms_as_mask_rom=masked,
                                       leak_mw=sum(e['leak_mw'] for e in inst), dyn_mw_upper=sum(e['dyn_mw'] for e in inst))
        t = result['tech'][str(nm)]
        print(f'== {nm} nm')
        for e in inst:
            extra = f"  mask ROM {e['mask_rom_mm2'][0]:.4f}-{e['mask_rom_mm2'][1]:.4f}" if e.get('mask_rom_mm2') else ''
            print(f"  {e['instance']:30.30s} {e['kind']} {e['ports']}p {e['words']:6d}x{e['bits']:3d}x{e['banks']} "
                  f"{e['model']:10s} {e['area_mm2']:8.4f} mm2  leak {e['leak_mw']:6.3f} mW  dyn<= {e['dyn_mw']:6.2f} mW{extra}")
        print(f"  TOTAL {t['area_mm2_roms_as_sram']:.4f} mm2 (ROMs as SRAM), {masked[0]:.4f}-{masked[1]:.4f} mm2 "
              f"(ROMs as mask ROM); leakage {t['leak_mw']:.2f} mW; dynamic <= {t['dyn_mw_upper']:.1f} mW")
    json.dump(result, open(os.path.join(out, 'memories.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
