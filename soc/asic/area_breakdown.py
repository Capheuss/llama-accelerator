#!/usr/bin/env python3
"""The accelerator's area by block, as a floorplan-style block diagram, from summarize.py's summary.json (#27).

  area_breakdown.py <summary.json> <out prefix>     writes <prefix>_45nm.png and <prefix>_28nm.png

Each figure:
- top: the whole split by IP block (GEMV core, engine, ROM tables, AXI interface) in one bar,
  with the MRD's area limit marked on the same scale;
- left: the design as a square drawn to scale (its side length on two edges), every block a rectangle inside it
  whose area is the block's: each IP block's region placed by COLUMNS (the ROM tables under the engine, the AXI
  interface over the GEMV core), its blocks in it as a squarified treemap (Bruls, Huizing, van Wijk 2000). Unequal squares cannot tile a square, so blocks are as close to square as the
  tiling allows; areas are exact. A block too small for its name carries a number;
- right: the key, every block with its number, area and share, so no block depends on colour alone.

45 nm is the synthesized and CACTI areas. 28 nm is scaled at summarize.py's ideal factors ((28/45)² for logic,
(28/32)² on CACTI's 32 nm memories). Titles: "<design> Accelerator (FreePDK45; 45 nm | 28 nm scaled): <area>";
subtitles: the dimensions, the technology, and (28 nm) the scaling ranges. It is a floorplan
of areas, not a placement: block positions mean nothing. Needs matplotlib (soc/asic/requirements.txt).

summary.json: {design, library, rom_model, limit_mm2, scaling: {logic: [lo, hi], memory: [lo, hi]},
               blocks: [{name, group, area_45_mm2, area_28_mm2: [lo, hi]}]}
"""
import json
import math
import sys
import textwrap

import matplotlib  # ty: ignore[import-not-found]  (requirements.txt; not in the lint venv)

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402  # ty: ignore[import-not-found]
from matplotlib import patheffects  # noqa: E402  # ty: ignore[import-not-found]
from matplotlib.patches import Rectangle  # noqa: E402  # ty: ignore[import-not-found]

# Groups are IP blocks, each its logic and its memories together: the GEMV core; the engine; its ROM tables, next to it
# but apart; the AXI interface (the master and its burst buffers). Categorical slots 1-4, in fixed order (validated:
# CVD and normal-vision separation pass; slots 3 and 4 are under 3:1 against the surface, so every block carries a
# text label or number in ink and a 2 px surface gap, never colour alone). The treemap lays the groups out in this
# order, so the ROM tables sit beside the engine.
GROUPS = [('GEMV core', '#2a78d6'), ('Engine', '#eb6834'), ('ROM tables', '#1baf7a'), ('AXI interface', '#eda100')]
COLOR = dict(GROUPS)
# The floorplan's columns, left to right, each a stack of groups top to bottom: the engine with its ROM tables
# beneath it, then the AXI interface over the GEMV core. Widths and heights follow area, so it stays to scale.
COLUMNS = [['Engine', 'ROM tables'], ['AXI interface', 'GEMV core']]
SURFACE, INK, INK2, GRID, LIMIT = '#fcfcfb', '#0b0b0b', '#52514e', '#c9c8c3', '#0b0b0b'


def mm2(x):
    return f'{x:.4f}' if x < 0.01 else f'{x:.3f}'


def squarify(values, x, y, w, h):
    """Rectangles (x, y, w, h) for values (summing to w x h, largest first): rows laid along the short side,
    each row kept while it lowers the worst aspect ratio (Bruls et al.)."""
    rects, vals = [], list(values)
    while vals:
        short = min(w, h)
        row, best = [], math.inf
        while vals:
            cand = row + [vals[0]]
            s = sum(cand)
            worst = max(max(short * short * v / (s * s), s * s / (short * short * v)) for v in cand)
            if worst > best:
                break
            row, best = cand, worst
            vals.pop(0)
        s = sum(row)
        if w >= h:  # a column at the left, as wide as the row's total / height
            cw, cy = s / h, y
            for v in row:
                rects.append((x, cy, cw, v / cw))
                cy += v / cw
            x, w = x + cw, w - cw
        else:  # a row at the bottom
            rh, cx = s / w, x
            for v in row:
                rects.append((cx, y, v / rh, rh))
                cx += v / rh
            y, h = y + rh, h - rh
    return rects


def group_rects(areas, side):
    """{group: (x, y, w, h)}: COLUMNS across the square, each column's groups stacked; any group not in COLUMNS goes
    in a last column of its own."""
    cols = [[g for g in c if areas.get(g, 0) > 0] for c in COLUMNS]
    rest = [g for g in areas if areas[g] > 0 and not any(g in c for c in cols)]
    cols = [c for c in cols + ([rest] if rest else []) if c]
    total = sum(areas[g] for c in cols for g in c)
    out, x = {}, 0.0
    for c in cols:
        w = side * sum(areas[g] for g in c) / total
        y = side
        for g in c:
            h = side * side * areas[g] / total / w
            y -= h
            out[g] = (x, y, w, h)
        x += w
    return out


def fits(ax, text, rect, pad=4):
    """text drawn in rect's centre, kept if it fits inside with padding; else removed and None."""
    r = ax.figure.canvas.get_renderer()
    (x0, y0), (x1, y1) = ax.transData.transform((rect[0], rect[1])), ax.transData.transform((rect[0] + rect[2], rect[1] + rect[3]))
    bb = text.get_window_extent(r)
    if bb.width <= abs(x1 - x0) - 2 * pad and bb.height <= abs(y1 - y0) - 2 * pad:
        return text
    text.remove()
    return None


def figure(s, node, out):
    if node == 45:
        rows = [dict(b, a=b['area_45_mm2'], hi=b['area_45_mm2']) for b in s['blocks']]
    else:
        rows = [dict(b, a=b['area_28_mm2'][0], hi=b['area_28_mm2'][1]) for b in s['blocks']]  # ideal scaling
    order = [g for g, _ in GROUPS]
    rows.sort(key=lambda b: (order.index(b['group']), -b['a']))
    for i, b in enumerate(rows, 1):
        b['n'] = i
    total = sum(b['a'] for b in rows)
    limit = s['limit_mm2']
    groups = [(g, [b for b in rows if b['group'] == g]) for g in order]
    groups = [(g, bs) for g, bs in groups if bs]
    side = math.sqrt(total)

    # layout in inches: title and subtitle, segmented bar and its legend, then the square and the key
    W, head, seg, leg, gap, sq, foot = 11.0, 0.95, 0.42, 0.34, 0.45, 5.6, 0.35
    H = head + seg + leg + gap + sq + foot
    fig = plt.figure(figsize=(W, H), dpi=160, facecolor=SURFACE)
    top = fig.add_axes([0.75 / W, (H - head - seg) / H, (W - 1.1) / W, seg / H])
    plan = fig.add_axes([0.75 / W, foot / H, sq / W, sq / H])
    key = fig.add_axes([(0.75 + sq + 0.45) / W, foot / H, (W - 0.75 - sq - 0.65) / W, sq / H])
    for ax in (top, plan, key):
        ax.set_facecolor(SURFACE)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    # the split by group, with the limit on the same scale
    span = max(total, limit) * 1.02
    top.set_xlim(0, span)
    top.set_ylim(-0.5, 0.5)
    left = 0.0
    for g, bs in groups:
        a = sum(b['a'] for b in bs)
        top.barh(0, a, left=left, height=0.8, color=COLOR[g], edgecolor=SURFACE, linewidth=2)
        for label in (f'{g}\n{a / total:.0%}', f'{a / total:.0%}'):
            if fits(top, top.text(left + a / 2, 0, label, ha='center', va='center', fontsize=8, color=INK),
                    (left, -0.4, a, 0.8), pad=2):
                break
        left += a
    top.axvline(limit, ymin=0, ymax=1.12, color=LIMIT, linewidth=1.2, linestyle=(0, (3, 2)), clip_on=False)
    top.text(limit, 1.16, f'MRD limit {limit} mm²', ha='right' if limit > span * 0.8 else 'center', va='bottom',
             fontsize=7.5, color=INK, transform=top.get_xaxis_transform())
    handles = [Rectangle((0, 0), 1, 1, color=COLOR[g]) for g, _ in groups]
    top.legend(handles, [g for g, _ in groups], ncol=len(groups), frameon=False, fontsize=8, loc='upper left',
               bbox_to_anchor=(0, -0.08), handlelength=1, handleheight=1, labelcolor=INK2, borderaxespad=0)

    # the design to scale: groups first, then each group's blocks inside its region
    lim_side = math.sqrt(limit)
    L = max(side, lim_side)  # the panel holds the die and the limit's square, on one scale
    m = L * 0.075  # room for the dimension lines
    plan.set_xlim(-m, L * 1.005)
    plan.set_ylim(-0.005 * L, L + m)
    plan.set_aspect('equal')
    grects = group_rects({g: sum(b['a'] for b in bs) for g, bs in groups}, side)
    for g, bs in groups:
        for b, r in zip(bs, squarify([b['a'] for b in bs], *grects[g])):
            plan.add_patch(Rectangle(r[:2], r[2], r[3], facecolor=COLOR[g], edgecolor=SURFACE, linewidth=2))
            cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
            wrapped = '\n'.join(textwrap.wrap(f"{b['n']}  {b['name']}", 16))
            for label, fs in ((f"{b['n']}  {b['name']}\n{mm2(b['a'])} mm²", 7.5), (f"{wrapped}\n{mm2(b['a'])} mm²", 7.5),
                              (f"{b['n']}\n{mm2(b['a'])}", 7.5), (f"{b['n']}", 7.5), (f"{b['n']}", 6)):
                # a halo in the tile's colour, above the limit's dashed outline, so the line breaks around text
                halo = [patheffects.withStroke(linewidth=3, foreground=COLOR[g])]
                if fits(plan, plan.text(cx, cy, label, ha='center', va='center', fontsize=fs, color=INK,
                                        linespacing=1.15, zorder=6, path_effects=halo), r, pad=3 if fs >= 7 else 1):
                    break
    plan.add_patch(Rectangle((0, 0), side, side, fill=False, edgecolor=INK, linewidth=1.2))
    plan.add_patch(Rectangle((0, 0), lim_side, lim_side, fill=False, edgecolor=LIMIT, linewidth=1.2,
                             linestyle=(0, (4, 3)), zorder=5))
    dim = f'{side:.2f} mm'
    ytop = L + m * 0.45  # above whichever square is taller, so the line clears the limit's outline
    plan.annotate('', xy=(0, ytop), xytext=(side, ytop),
                  arrowprops=dict(arrowstyle='<->', color=INK2, linewidth=0.8, shrinkA=0, shrinkB=0))
    plan.plot([side, side], [side, ytop], color=GRID, linewidth=0.6)  # extension line from the die's corner
    plan.text(side / 2, ytop + m * 0.1, dim, ha='center', va='bottom', fontsize=8, color=INK)
    plan.annotate('', xy=(-m * 0.45, 0), xytext=(-m * 0.45, side),
                  arrowprops=dict(arrowstyle='<->', color=INK2, linewidth=0.8, shrinkA=0, shrinkB=0))
    plan.text(-m * 0.55, side / 2, dim, ha='right', va='center', rotation=90, fontsize=8, color=INK)

    # the key: every block, by group
    key.set_xlim(0, 1)
    key.set_ylim(0, 1)
    lines = len(rows) + len(groups) + 2
    step = min(0.055, 0.98 / lines)
    y = 0.99
    for g, bs in groups:
        key.text(0.0, y, g, fontsize=8.5, color=INK, weight='bold', va='top')
        y -= step
        for b in bs:
            key.add_patch(Rectangle((0.0, y - step * 0.42), 0.03, step * 0.36, facecolor=COLOR[g], edgecolor='none'))
            v = f"{mm2(b['a'])} mm²"
            key.text(0.045, y - step * 0.24, f"{b['n']}", fontsize=7.5, color=INK, va='center')
            key.text(0.095, y - step * 0.24, b['name'], fontsize=7.5, color=INK, va='center')
            key.text(1.0, y - step * 0.24, f"{v}  {b['a'] / total:4.0%}", fontsize=7.5, color=INK2, va='center', ha='right')
            y -= step
    y -= step * 0.4
    key.plot([0.0, 0.03], [y - step * 0.24] * 2, color=LIMIT, linewidth=1.2, linestyle=(0, (4, 3)))
    key.text(0.045, y - step * 0.24, f'MRD limit, {limit} mm²: a {lim_side:.3f} mm square on the same scale',
             fontsize=7.5, color=INK, va='center')

    dims = f'{side:.2f} mm x {side:.2f} mm'
    tech = 'FreePDK45 (NanGate45)'
    if node == 45:
        title = f"{s['design']} Accelerator (FreePDK45; 45 nm): {total:.3f} mm²"
        sub = f'{dims}   ·   {tech}'
    else:
        lg, mm = s['scaling']['logic'], s['scaling']['memory']
        title = f"{s['design']} Accelerator (FreePDK45; 28 nm scaled): {total:.3f} mm²"
        sub = f'{dims}   ·   {tech}   ·   28 nm scaling: logic x {lg[0]:.2f}–{lg[1]:.2f}, memories x {mm[0]:.2f}–{mm[1]:.2f}'
    fig.text(0.75 / W * 0.4, 1 - 0.22 / H, title, fontsize=12, color=INK, weight='bold', va='top')
    fig.text(0.75 / W * 0.4, 1 - 0.55 / H, sub, fontsize=8, color=INK2, va='top')
    fig.savefig(out, facecolor=SURFACE)
    print(f'area_breakdown: {out} ({len(rows)} blocks, {total:.3f} mm2 at {node} nm, side {side:.3f} mm)')


def main():
    s = json.load(open(sys.argv[1]))
    prefix = sys.argv[2]
    for node in (45, 28):
        figure(s, node, f'{prefix}_{node}nm.png')


if __name__ == '__main__':
    main()
