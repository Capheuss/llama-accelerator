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
import glob, json, os, re, sys

LIMIT_MM2 = 0.5
LOGIC_28 = (0.39, 0.50)          # (28/45)^2, and a real 45 -> 28 nm density gain
MEMORY_28_FROM_32 = (0.77, 0.85)  # (28/32)^2, and a half-node's real gain

# (pattern on the instance's path below the top, block, group), first match wins; searched, not anchored:
# HLS's instance names differ between designs only in their numbering
BLOCKS = [
    (r'run_rows.*(mac_U0|expand_scales_U0|finish_U0)', 'GEMV datapath (MAC, scales, rounding)', 'GEMV core'),
    (r'run_rows', 'GEMV reader, writer and FIFOs', 'GEMV core'),
    (r'attention', 'Attention', 'Engine logic'),
    (r'rmsnorm', 'RMSNorm', 'Engine logic'),
    (r'rope2', 'RoPE rotation', 'Engine logic'),
    (r'SWIGLU', 'SwiGLU', 'Engine logic'),
    (r'a16_from', 'A16 conversions', 'Engine logic'),
    (r'write_record|read_record', 'KV cache records', 'Engine logic'),
    (r'read_header', 'Model header checks', 'Engine logic'),
    (r'soc_engine_job', 'Engine control, vectors and residuals', 'Engine logic'),
    (r'gmem_m_axi', 'AXI master and top-level logic', 'Interfaces'),
    (r'control_s_axi', 'Control registers (AXI-Lite)', 'Interfaces'),
]
# Genus flattens most of the AXI master's control into the top level once its RAM arrays are black boxes, so the
# two are one block
ROOT_BLOCK = ('AXI master and top-level logic', 'Interfaces')
ROM_NAMES = {'ENG_ROPE': 'RoPE sine/cosine ROM', 'ENG_SIG': 'SwiGLU sigmoid ROM', 'ENG_EXP2': 'Attention exp2 ROM'}


def memory_group(e):
    if e['owner'] == 'gmem_m_axi':
        return 'AXI burst buffers', 'Scratchpad RAM'
    if e['kind'] == 'ROM':
        for k, n in ROM_NAMES.items():
            if k in e['instance']:
                return n, 'ROM tables'
        return 'Small ROMs', 'ROM tables'
    i = e['instance']
    if 'act_v' in i or 'act_e' in i or 'cbuf' in i:
        return 'GEMV activation and result buffers', 'Scratchpad RAM'
    if e['owner'].startswith('attention'):
        return 'Attention buffers', 'Scratchpad RAM'
    return 'Engine vectors and staging', 'Scratchpad RAM'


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

    bl = sorted(blocks.values(), key=lambda b: -b['area_45_mm2'])
    t45 = sum(b['area_45_mm2'] for b in bl)
    t28 = [sum(b['area_28_mm2'][k] for b in bl) for k in (0, 1)]
    s = dict(design=design, library='NanGate45', rom_model=rom_model, limit_mm2=LIMIT_MM2, clock_ns=float(clock),
             scaling=dict(logic=list(LOGIC_28), memory=list(MEMORY_28_FROM_32)), blocks=bl,
             totals=dict(total_45_mm2=t45, total_28_mm2=t28, logic_45_mm2=logic_um2 / 1e6),
             timing=dict(slack_ps=int(slack.group(1)) if slack else None),
             power_45=dict(logic_w=float(pw.group(4)) if pw else None, logic_leak_w=float(pw.group(1)) if pw else None,
                           rom_logic_w=rom_power, memory_leak_mw=mem_leak, memory_dyn_upper_mw=mem_dyn))
    json.dump(s, open(os.path.join(run, 'summary.json'), 'w'), indent=1)

    L = [f'# {design}: ASIC estimate (#27)', '',
         f'NanGate45 logic (Genus) at {clock} ns, memories by CACTI (ITRS low-power), ROMs {rom_model}; 28 nm scaled '
         f'(logic x {LOGIC_28[0]}-{LOGIC_28[1]}, memories from CACTI 32 nm x {MEMORY_28_FROM_32[0]}-{MEMORY_28_FROM_32[1]}).', '',
         '| | 45 nm | 28 nm (ideal scaling) | 28 nm (a real node\'s gain) | MRD |', '| --- | ---: | ---: | ---: | ---: |',
         f'| Area | {t45:.3f} mm² | **{t28[0]:.3f} mm²** | {t28[1]:.3f} mm² | ≤ {LIMIT_MM2} mm² |',
         f"| Timing at {clock} ns | slack {s['timing']['slack_ps']} ps | | | |",
         f"| Power (rough: default activity; memory reads as an upper bound) | logic {s['power_45']['logic_w'] * 1e3 if pw else float('nan'):.0f} mW"
         f" + ROMs {rom_power * 1e3:.0f} mW + memory leakage {mem_leak:.1f} mW + memory reads ≤ {mem_dyn:.0f} mW | | | < 100 mW |",
         '', '| Block | Group | 45 nm (mm²) | 28 nm, ideal (mm²) | 28 nm, real gain (mm²) | Share |',
         '| --- | --- | ---: | ---: | ---: | ---: |']
    for b in bl:
        L.append(f"| {b['name']} | {b['group']} | {b['area_45_mm2']:.4f} | {b['area_28_mm2'][0]:.4f} | {b['area_28_mm2'][1]:.4f} | "
                 f"{b['area_45_mm2'] / t45:.1%} |")
    open(os.path.join(run, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print(f'summarize: {design} {t45:.3f} mm2 at 45 nm, {t28[0]:.3f} at 28 nm (ideal; {t28[1]:.3f} at a real gain) -> {run}/summary.md')


if __name__ == '__main__':
    main()
