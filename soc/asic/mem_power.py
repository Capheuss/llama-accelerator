#!/usr/bin/env python3
"""The on-chip memories' power over real token jobs (#33), from CACTI's energies and the SAIF's access counts.

  mem_power.py <memories dir (mem_cacti.py's)> <power.saif> <out.json> [clock ns]

For every memory instance in memories.json: accesses from the SAIF, as the cycles its enable is high (T1 / clock
period) on each port: ce0 / ce1 for HLS's RAMs and ROMs, re / we for every AXI master's FIFO arrays, rden / we for
the RAM-based stream FIFOs' arrays (#128); writes as the cycles
we0 (or we) is high. Dynamic power = (reads x CACTI's read energy + writes x its write energy) / the simulated
time; leakage is CACTI's (subthreshold plus gate). Energies are CACTI's for its power-of-two model of each array
(mem_cacti.py), so slightly high for an array smaller than that. ROMs synthesized as logic get CACTI's read energy
too (an upper bound for a mask ROM) and summarize.py takes their leakage from Genus.
"""
import json
import os
import re
import sys


def tokens(path):
    tok = re.compile(r'\(|\)|"[^"]*"|[^\s()]+')
    with open(path) as f:
        for line in f:
            yield from tok.findall(line)


def parse_saif(path, want=None):
    """{instance path: {net: (T0, T1)}} for nets named in want (all if None), the duration and the timescale (s).
    SAIF 2.0: (INSTANCE name (NET (sig (T0 v) (T1 v) ...) ...) (INSTANCE ...) ...)."""
    nets, path_, ctx = {}, [], []
    duration, scale = 0.0, 1e-12
    units = {'s': 1, 'ms': 1e-3, 'us': 1e-6, 'ns': 1e-9, 'ps': 1e-12, 'fs': 1e-15}
    it = tokens(path)
    for t in it:
        if t == '(':
            key = next(it)
            if key == 'INSTANCE':
                path_.append(next(it).strip('"'))
                ctx.append('inst')
            elif key in ('NET', 'PORT'):
                ctx.append('nets')
            elif key == 'DURATION':
                duration = float(next(it))
                ctx.append('x')
            elif key == 'TIMESCALE':
                v = next(it)
                m = re.match(r'([\d.]+)([a-z]*)$', v)
                assert m, f'SAIF TIMESCALE {v!r}'
                n, u = float(m.group(1)), m.group(2) or next(it)
                scale = n * units[u]
                ctx.append('x')
            elif ctx and ctx[-1] == 'nets':
                vals, depth = {}, 1  # this net's (T0 v) (T1 v) ... entries, to its closing parenthesis
                while depth:
                    u = next(it)
                    if u == '(':
                        k, v = next(it), next(it)
                        vals[k] = v
                        next(it)  # its ')'
                    elif u == ')':
                        depth -= 1
                if want is None or key in want:
                    nets.setdefault('/'.join(path_), {})[key] = (float(vals.get('T0', 0)), float(vals.get('T1', 0)))
            else:
                ctx.append('x')
        elif t == ')':
            if ctx and ctx.pop() == 'inst':
                path_.pop()
    return nets, duration, scale


def cacti_energies(mdir, module, instance, tech='0.045'):
    out = os.path.join(mdir, f'{module}__{instance}_{tech}.out')
    if not os.path.exists(out):
        return None
    txt = open(out).read()
    r = re.search(r'Total dynamic read energy per access \(nJ\):\s*([\d.eE+-]+)', txt)
    w = re.search(r'Total dynamic write energy per access \(nJ\):\s*([\d.eE+-]+)', txt)
    return float(r.group(1)) if r else 0.0, float(w.group(1)) if w else (float(r.group(1)) if r else 0.0)


def main():
    mdir, saif, out = sys.argv[1:4]
    clock_ns = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
    mem = json.load(open(os.path.join(mdir, 'memories.json')))
    nets, duration, scale = parse_saif(saif, want={'ce0', 'ce1', 'we0', 're', 'we', 'rden'})
    t_s = duration * scale
    period = clock_ns * 1e-9 / scale  # one clock in SAIF time units
    by_leaf = {}
    for path, ns in nets.items():
        # generate blocks prefix instance names (genblk1\\.U_fifo_mem): drop the escapes, keep the last part
        clean = '/'.join(re.sub(r'\\', '', x).split('.')[-1] for x in path.split('/'))
        by_leaf.setdefault(clean.rsplit('/', 1)[-1], []).append((clean, ns))
    rows, tot_dyn, tot_leak, missing = [], 0.0, 0.0, []
    for e in mem['tech']['45']['instances']:
        axi = e['owner'].endswith('_m_axi')
        if axi:
            # the AXI FIFOs in the RTL: the read- and write-data buffers' RAM arrays, and the write throttle's
            # request FIFO, still a shift register there (axi_mem.py makes it RAM-backed only for synthesis); one
            # set per master (gmem, v4's gmemw), told apart by the master's instance in the path
            kind = re.sub(r'^AXI (\w+ )?(?=read|write)', '', e['instance'])
            leaf, parent = {'read-data buffer': ('U_fifo_mem', 'buff_rdata'),
                            'write-data buffer': ('U_fifo_mem', 'buff_wdata'),
                            'write-request FIFO': ('U_fifo_srl', 'data_fifo')}[kind]
            cands = [c for c in by_leaf.get(leaf, []) if parent in c[0] and re.search(r'(^|/)' + e['owner'] + r'_U/', c[0])]
            ports = (('re', 'read'), ('we', 'write'))
        elif e.get('fifo'):
            # a RAM-based stream FIFO's array (#128): U_soc_gemv_<module> inside the FIFO instance (wq_U, value_s_U)
            cands = [c for c in by_leaf.get('U_soc_gemv_' + e['module'], [])
                     if re.search(r'(^|/)' + re.escape(e['instance']) + r'/[^/]+$', c[0])]
            ports = (('rden', 'read'), ('we', 'write'))
        else:
            # HLS memories: an instance name can repeat in different blocks (y_V_U in rmsnorm and soc_engine_job),
            # so its parent must be the block whose report listed it (grp_<owner>_fu_<n>)
            cands = by_leaf.get(e['instance'], [])
            own = [c for c in cands if re.search(r'(^|/)grp_' + re.escape(e['owner']) + r'_fu_\d+/[^/]+$', c[0])]
            cands = own or (cands if len(cands) == 1 else [])
            ports = (('ce0', 'access'), ('ce1', 'access'), ('we0', 'write'))
        if not cands:
            missing.append(f"{e['owner']}/{e['instance']}")
        reads = writes = 0.0
        for _, ns in cands:
            acc = sum(ns[p][1] for p, k in ports if k in ('access', 'read') and p in ns) / period
            wr = sum(ns[p][1] for p, k in ports if k == 'write' and p in ns) / period
            if not axi and not e.get('fifo'):
                acc = max(acc - wr, 0.0)  # ce0 is high on the writes too
            reads += acc
            writes += wr
        en = cacti_energies(mdir, e['module'], e['instance']) or (0.0, 0.0)
        dyn_mw = (reads * en[0] + writes * en[1]) * 1e-9 / t_s * 1e3 if t_s else 0.0
        tot_dyn += dyn_mw
        tot_leak += e['leak_mw']
        rows.append(dict(instance=e['instance'], module=e['module'], owner=e['owner'], kind=e['kind'],
                         fifo=e.get('fifo', False), words=e['words'],  # summarize.py's memory_group needs both
                         instances_found=len(cands), reads=reads, writes=writes, read_nj=en[0], write_nj=en[1],
                         dyn_mw=dyn_mw, leak_mw=e['leak_mw']))
    res = dict(saif=saif, simulated_s=t_s, cycles=t_s / (clock_ns * 1e-9), dyn_mw=tot_dyn, leak_mw=tot_leak,
               missing=missing, instances=rows)
    json.dump(res, open(out, 'w'), indent=1)
    print(f'mem_power: {len(rows)} memories over {t_s * 1e6:.1f} us ({res["cycles"]:.0f} cycles): dynamic {tot_dyn:.2f} mW, '
          f'leakage {tot_leak:.2f} mW; not found in the SAIF: {missing or "none"}')
    if missing:
        # a memory the SAIF does not hold would count 0 dynamic power and quietly lower the total (an HLS rebuild that
        # renames an instance, say): stop the run instead, naming them
        sys.exit(f'mem_power: {len(missing)} memories not in the SAIF, so their power is unknown: {", ".join(missing)}')


if __name__ == '__main__':
    main()
