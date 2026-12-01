#!/usr/bin/env python3
"""One design's ASIC estimate, from run_asic.sh's outputs, against the MRD (#27).

  summarize.py <design> <run dir> <HLS project dir> <clock ns>

Reads <run dir>/logic (Genus: area_hier.rpt, timing.rpt, power.rpt), <run dir>/roms/*/ (each ROM as logic) and
<run dir>/memories/memories.json (CACTI). Writes <run dir>/summary.json (area_breakdown.py's input) and
<run dir>/summary.md.

Blocks. Logic: Genus's per-instance area, each instance to the first rule (BLOCKS) its name matches, else its
parent's block; an instance's own area (its total less its children's) goes to its block. Memories: CACTI's,
by owner (MEMORY_GROUP). ROMs: synthesized as logic (rom.tcl), where that run exists, else CACTI's mask-ROM
midpoint.

28 nm, scaled: logic (and the ROMs as logic, and the flip-flop memories) x LOGIC_28; CACTI memories from their
32 nm result x MEMORY_28_FROM_32. The low end is ideal scaling, the high end a real node's.
"""
import glob
import json
import os
import re
import sys
from typing import Any

LIMIT_MM2 = 0.5
LIMIT_MW = 100.0
# 28 nm power, scaled [E]: dynamic power goes with switched capacitance x supply voltage squared: about 0.62x the
# capacitance (28/45, linear dimensions) x (0.9 V / 1.1 V)^2 = 0.41; leakage held at 45 nm's (it does not fall with
# the node, and there is no 28 nm library to say by how much it rises)
DYN_28 = 0.41
LOGIC_28 = (0.39, 0.50)          # (28/45)^2, and a real 45 -> 28 nm density gain
MEMORY_28_FROM_32 = (0.77, 0.85)  # (28/32)^2, and a half-node's real gain

# (pattern on the instance's path below the top, block, group), first match wins; searched, not anchored:
# HLS's instance names differ between designs only in their numbering
BLOCKS = [
    # groups are IP blocks: the GEMV core, the engine (its logic and its scratchpad), the ROM tables, the AXI interface
    # v4 (#128): the sinks run inside the GEMV's dataflow (run_rows), so they come first
    (r'engine_sink', 'GEMV sinks (q/k/v, residual and sum of squares, SwiGLU, V maxima)', 'Engine'),
    (r'run_rows.*(mac_U0|expand_scales_U0|finish_U0)', 'GEMV datapath (MAC, scales, rounding)', 'GEMV core'),
    (r'run_rows', 'GEMV reader, writer and FIFOs', 'GEMV core'),
    (r'weight_reader|wq_U', "Weight reader (v4) and its FIFO's control", 'GEMV core'),
    (r'attention', 'Attention', 'Engine'),
    (r'rmsnorm', 'RMSNorm', 'Engine'),
    (r'rope', 'RoPE rotation', 'Engine'),
    (r'SWIGLU', 'SwiGLU', 'Engine'),
    (r'a16_from|blk_vals|blk_exp', 'A16 and A8 conversions', 'Engine'),
    (r'write_record|read_record', 'KV cache records', 'Engine'),
    (r'read_header', 'Model header checks', 'Engine'),
    (r'soc_engine_job', 'Engine control, vectors and residuals', 'Engine'),
    (r'gmemw_m_axi', 'Weight reader AXI master (v4)', 'AXI interface'),
    (r'gmem_m_axi', 'AXI master and top-level logic', 'AXI interface'),
    (r'control_s_axi', 'Control registers (AXI-Lite)', 'AXI interface'),
]
# Genus flattens most of the AXI master's control into the top level once its RAM arrays are black boxes, so the
# two are one block
ROOT_BLOCK = ('AXI master and top-level logic', 'AXI interface')
ROM_NAMES = {'ENG_ROPE': 'RoPE sine/cosine ROM', 'ENG_SIG': 'SwiGLU sigmoid ROM', 'ENG_EXP2': 'Attention exp2 ROM'}


def memory_group(e):
    if e['owner'].endswith('_m_axi'):
        return 'AXI burst buffers', 'AXI interface'
    if e.get('fifo'):
        return (f"Weight FIFO (v4, {e['words']:,} beats)" if e['instance'] == 'wq_U' else 'GEMV stream FIFOs'), 'GEMV core'
    if e['kind'] == 'ROM':
        for k, n in ROM_NAMES.items():
            if k in e['instance']:
                return n, 'ROM tables'
        return 'Small ROMs', 'ROM tables'
    i = e['instance']
    if 'act_v' in i or 'act_e' in i or 'cbuf' in i:
        return 'GEMV activation and result buffers', 'GEMV core'
    if e['owner'].startswith('attention'):
        return 'Attention buffers', 'Engine'
    return 'Engine vectors and staging', 'Engine'


def parse_hier(path):
    """Genus report_area rows: (depth, instance, total area um2), in order."""
    rows = []
    for line in open(path):
        m = re.match(r'^(\s*)(\S+)\s+(?:\S+\s+)?(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s', line)
        if m and not line.startswith('-'):
            rows.append((len(m.group(1)) // 2, m.group(2), float(m.group(6))))
    return rows


def logic_blocks(rows):
    """Each instance's own area to its block (BLOCKS, else its parent's)."""
    nodes = []
    stack = []
    for depth, name, area in rows:
        node = dict(name=name, area=area, kids=[])
        while stack and stack[-1][0] >= depth:
            stack.pop()
        (stack[-1][1]['kids'] if stack else nodes).append(node)
        stack.append((depth, node))
    out = {}

    def walk(node, block, path):
        path = f"{path}/{node['name']}"  # rules match the instance's path, so a child can be told by its parent
        for pat, b, g in BLOCKS:
            if re.search(pat, path.split('/', 2)[-1] if path.count('/') > 1 else node['name']):
                block = (b, g)
                break
        own = node['area'] - sum(k['area'] for k in node['kids'])
        out[block] = out.get(block, 0.0) + own
        for k in node['kids']:
            walk(k, block, path)

    for n in nodes:
        walk(n, ROOT_BLOCK, '')
    return out


def parse_power_hier(path):
    """Genus report_power -by_hierarchy rows: (level, instance path, total W), in order."""
    rows = []
    for line in open(path):
        m = re.match(r'^\s*\d+\s+[\d.]+%\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+(\d+)\s+(\S+)', line)
        if m:
            rows.append((int(m.group(5)), m.group(6), float(m.group(4))))
    return rows


def power_blocks(rows):
    """Each listed instance's own power (its total less its listed children's) to its block, by BLOCKS on its path."""
    out = {}
    for i, (lvl, path, w) in enumerate(rows):
        kids = 0.0
        for lvl2, _, w2 in rows[i + 1:]:
            if lvl2 <= lvl:
                break
            if lvl2 == lvl + 1:
                kids += w2
        sub = path.split('/', 2)[-1] if path.count('/') > 1 else ''
        block = ROOT_BLOCK
        for pat, b, g in BLOCKS:
            if sub and re.search(pat, sub):
                block = (b, g)
                break
        out[block] = out.get(block, 0.0) + (w - kids)
    return out


def subtotal(path):
    """(leakage, internal, switching, total) in W from a report_power Subtotal line, or None."""
    m = rpt_total(path, r'^\s*Subtotal\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)')
    return tuple(float(m.group(k)) for k in (1, 2, 3, 4)) if m else None


def rpt_total(path, pattern):
    m = re.search(pattern, open(path).read(), re.M) if os.path.exists(path) else None
    return m


def main():
    design, run, hls, clock = sys.argv[1:5]
    rows = parse_hier(os.path.join(run, 'logic/area_hier.rpt'))
    logic = logic_blocks(rows)
    logic_um2 = rows[0][2]
    slack = rpt_total(os.path.join(run, 'logic/timing.rpt'), r'Slack:=\s*(-?\d+)')
    pw = rpt_total(os.path.join(run, 'logic/power.rpt'), r'^\s*Subtotal\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)')
    mem = json.load(open(os.path.join(run, 'memories/memories.json')))
    m45, m32 = mem['tech']['45']['instances'], {(e['instance'], e['module']): e for e in mem['tech']['32']['instances']}

    roms = {}
    for d in glob.glob(os.path.join(run, 'roms/*')):
        a = rpt_total(os.path.join(d, 'area.rpt'), r'^soc_gemv\S*\s+(\d+)\s+([\d.]+)')
        p = rpt_total(os.path.join(d, 'power.rpt'), r'^\s*Subtotal\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)')
        if a:
            roms[os.path.basename(d)] = dict(area_mm2=float(a.group(2)) / 1e6, power_w=float(p.group(4)) if p else 0.0)

    blocks = {}

    def add(name, group, a45, a28):
        b = blocks.setdefault(name, dict(name=name, group=group, area_45_mm2=0.0, area_28_mm2=[0.0, 0.0]))
        b['area_45_mm2'] += a45
        b['area_28_mm2'] = [b['area_28_mm2'][k] + a28[k] for k in (0, 1)]

    for (name, group), um2 in logic.items():
        a = um2 / 1e6
        add(name, group, a, [a * f for f in LOGIC_28])
    rom_model, mem_leak, mem_dyn, rom_power = 'as logic (NanGate45)', 0.0, 0.0, 0.0
    for e in m45:
        name, group = memory_group(e)
        e32 = m32[(e['instance'], e['module'])]
        mod = 'soc_gemv_' + e['module']
        if e['kind'] == 'ROM' and mod in roms:
            a = roms[mod]['area_mm2']
            add(name, group, a, [a * f for f in LOGIC_28])
            rom_power += roms[mod]['power_w']
            continue
        if e['kind'] == 'ROM' and e.get('mask_rom_mm2'):
            rom_model = 'as mask ROM (scaled CACTI) where not synthesized'
            a, a_32 = sum(e['mask_rom_mm2']) / 2, sum(e32['mask_rom_mm2']) / 2
        else:
            a, a_32 = e['area_mm2'], e32['area_mm2']
        a28 = [a * f for f in LOGIC_28] if e['model'] == 'flip-flops' else [a_32 * f for f in MEMORY_28_FROM_32]
        add(name, group, a, a28)
        mem_leak += e['leak_mw']
        mem_dyn += e['dyn_mw']

    # power (#33): with the SAIF when the run has one (logic/power_category.rpt, memories/power.json)
    pw_rows = os.path.join(run, 'logic/power_hier.rpt')
    have_saif = os.path.exists(os.path.join(run, 'logic/power_category.rpt'))
    power = None
    if have_saif:
        cat = subtotal(os.path.join(run, 'logic/power_category.rpt'))
        mp = json.load(open(os.path.join(run, 'memories/power.json')))
        for (name, group), w in power_blocks(parse_power_hier(pw_rows)).items():
            b = blocks.setdefault(name, dict(name=name, group=group, area_45_mm2=0.0, area_28_mm2=[0.0, 0.0]))
            b['power_mw'] = b.get('power_mw', 0.0) + w * 1e3
        mem_dyn = mem_leak = rom_leak_logic = 0.0
        for r in mp['instances']:
            name, group = memory_group(dict(r, kind=r['kind']))
            mod = 'soc_gemv_' + r['module']
            if r['kind'] == 'ROM' and mod in roms:
                p = subtotal(os.path.join(run, 'roms', mod, 'power.rpt'))
                leak = p[0] * 1e3 if p else r['leak_mw']  # a ROM built as logic leaks as its gates do
                rom_leak_logic += leak
            else:
                leak = r['leak_mw']
            b = blocks.setdefault(name, dict(name=name, group=group, area_45_mm2=0.0, area_28_mm2=[0.0, 0.0]))
            b['power_mw'] = b.get('power_mw', 0.0) + r['dyn_mw'] + leak
            mem_dyn += r['dyn_mw']
            mem_leak += leak
        logic_mw = cat[3] * 1e3
        logic_leak, logic_dyn = cat[0] * 1e3, (cat[1] + cat[2]) * 1e3
        total45 = logic_mw + mem_dyn + mem_leak
        total28 = (logic_dyn + mem_dyn) * DYN_28 + logic_leak + mem_leak
        # energy per token: the window's energy over its tokens (the window also holds the co-simulation's header
        # checks, about 3%, so this is slightly high); at 28 nm the same scaling as the power
        ntok = int(os.environ.get('ASIC_TOKENS', '2'))
        e45 = total45 * 1e-3 * mp['simulated_s'] / ntok * 1e6  # uJ
        e28 = total28 * 1e-3 * mp['simulated_s'] / ntok * 1e6
        power = dict(source='SAIF of real token jobs', simulated_us=mp['simulated_s'] * 1e6, cycles=mp['cycles'],
                     tokens=ntok, energy_45_uj_per_token=e45, energy_28_uj_per_token=e28,
                     logic_mw=logic_mw, logic_leak_mw=logic_leak, logic_internal_mw=cat[1] * 1e3,
                     logic_switching_mw=cat[2] * 1e3, memory_dyn_mw=mem_dyn, memory_leak_mw=mem_leak,
                     total_45_mw=total45, total_28_mw=total28, dyn_28_factor=DYN_28)

    bl = sorted(blocks.values(), key=lambda b: -b['area_45_mm2'])
    t45 = sum(b['area_45_mm2'] for b in bl)
    t28 = [sum(b['area_28_mm2'][k] for b in bl) for k in (0, 1)]
    s: dict[str, Any]
    s = dict(design=design, library='NanGate45', rom_model=rom_model, limit_mm2=LIMIT_MM2, clock_ns=float(clock),
             scaling=dict(logic=list(LOGIC_28), memory=list(MEMORY_28_FROM_32)), blocks=bl,
             totals=dict(total_45_mm2=t45, total_28_mm2=t28, logic_45_mm2=logic_um2 / 1e6),
             timing=dict(slack_ps=int(slack.group(1)) if slack else None), power=power,
             power_45=dict(logic_w=float(pw.group(4)) if pw else None, logic_leak_w=float(pw.group(1)) if pw else None,
                           rom_logic_w=rom_power, memory_leak_mw=mem_leak, memory_dyn_upper_mw=mem_dyn))
    json.dump(s, open(os.path.join(run, 'summary.json'), 'w'), indent=1)

    L = [f'# {design}: ASIC estimate (#27)', '',
         f'NanGate45 logic (Genus) at {clock} ns, memories by CACTI (ITRS low-power), ROMs {rom_model}; 28 nm scaled '
         f'(logic x {LOGIC_28[0]}-{LOGIC_28[1]}, memories from CACTI 32 nm x {MEMORY_28_FROM_32[0]}-{MEMORY_28_FROM_32[1]}).', '',
         '| | 45 nm | 28 nm (ideal scaling) | 28 nm (a real node\'s gain) | MRD |', '| --- | ---: | ---: | ---: | ---: |',
         f'| Area | {t45:.3f} mm² | **{t28[0]:.3f} mm²** | {t28[1]:.3f} mm² | ≤ {LIMIT_MM2} mm² |',
         f"| Timing at {clock} ns | slack {s['timing']['slack_ps']} ps | | | |",
         (f"| Power (SAIF of {power['cycles']:.0f} cycles of real token jobs) | {power['total_45_mw']:.1f} mW: logic "
          f"{power['logic_mw']:.1f} (leakage {power['logic_leak_mw']:.1f}, internal {power['logic_internal_mw']:.1f}, switching "
          f"{power['logic_switching_mw']:.1f}), memories {power['memory_dyn_mw']:.1f} dynamic + {power['memory_leak_mw']:.1f} leakage | "
          f"**{power['total_28_mw']:.1f} mW** (dynamic x {DYN_28}, leakage as 45 nm) | | < {LIMIT_MW:.0f} mW |\n"
          f"| Energy per token ({power['tokens']} tokens, {power['simulated_us']:.0f} us at {clock} ns) | "
          f"{power['energy_45_uj_per_token']:.1f} uJ | **{power['energy_28_uj_per_token']:.1f} uJ** | | |") if power else
         f"| Power (rough: default activity; memory reads as an upper bound) | logic {s['power_45']['logic_w'] * 1e3 if pw else float('nan'):.0f} mW"
         f" + ROMs {rom_power * 1e3:.0f} mW + memory leakage {mem_leak:.1f} mW + memory reads ≤ {mem_dyn:.0f} mW | | | < 100 mW |",
         '', '| Block | Group | 45 nm (mm²) | 28 nm, ideal (mm²) | 28 nm, real gain (mm²) | Share | Power, 45 nm (mW) |',
         '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for b in bl:
        # the power cell alone is empty when the run has no power (ASIC_POWER=0); the rest of the row always prints
        power_cell = f" {b['power_mw']:.2f} |" if 'power_mw' in b else " |"
        L.append(f"| {b['name']} | {b['group']} | {b['area_45_mm2']:.4f} | {b['area_28_mm2'][0]:.4f} | {b['area_28_mm2'][1]:.4f} | "
                 f"{b['area_45_mm2'] / t45:.1%} |" + power_cell)
    open(os.path.join(run, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print(f'summarize: {design} {t45:.3f} mm2 at 45 nm, {t28[0]:.3f} at 28 nm (ideal; {t28[1]:.3f} at a real gain) -> {run}/summary.md')


if __name__ == '__main__':
    main()
