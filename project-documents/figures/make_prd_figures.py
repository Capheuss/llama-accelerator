#!/usr/bin/env python3
"""The PRD's design diagrams (section 5), drawn with matplotlib in the style of the final presentation.

  make_prd_figures.py [out dir]     writes system_memory_flow.png, accelerator_datapath.png,
                                    software_flow.png and hal_schedule.png (default: this script's directory)

Needs matplotlib (soc/asic/requirements.txt). The diagrams describe the submitted design: the v4 A16Q4 engine
with the A8 KV cache and the 1,024-beat weight FIFO, and the HAL's token path.
"""
import os
import sys

import matplotlib  # ty: ignore[import-not-found]  (soc/asic/requirements.txt; not in the lint venv)

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402  # ty: ignore[import-not-found]
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402  # ty: ignore[import-not-found]

plt.rcParams['font.family'] = ['Liberation Sans', 'DejaVu Sans']

INK = '#2d3a45'
MUTED = '#4a5560'
GREY_FILL, GREY_EDGE = '#f3f3f3', '#d3d3d3'
WHITE = '#ffffff'
BLUE_FILL, BLUE_EDGE, BLUE = '#e8f0fa', '#b9cde6', '#1f4e79'
KV_FILL, KV_EDGE, RUST = '#fbeee3', '#ecc9ad', '#9c3d12'
ORANGE = '#c55a11'


def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=160, facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, title=None, sub=None, fill=GREY_FILL, edge=GREY_EDGE, color=INK, size=13, subsize=10.5,
        title_dy=None, weight='bold'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.12', fc=fill, ec=edge, lw=1.2))
    cx = x + w / 2
    if title and sub:
        ty = y + h / 2 + (title_dy if title_dy is not None else 0.16)
        ax.text(cx, ty, title, ha='center', va='center', fontsize=size, color=color, weight=weight)
        ax.text(cx, y + h / 2 - 0.2, sub, ha='center', va='center', fontsize=subsize, color=MUTED, linespacing=1.3)
    elif title:
        ax.text(cx, y + h / 2, title, ha='center', va='center', fontsize=size, color=color, weight=weight,
                linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color=BLUE, dashed=False, both=False, lw=2.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='<|-|>' if both else '-|>', mutation_scale=16,
                                 color=color, lw=lw, linestyle=(0, (4, 3)) if dashed else '-', shrinkA=0, shrinkB=0))


def label(ax, x, y, title, sub, color, ha='left'):
    ax.text(x, y, title, ha=ha, va='bottom', fontsize=11.5, color=color, weight='bold')
    ax.text(x, y - 0.08, sub, ha=ha, va='top', fontsize=10.5, color=INK)


def system_memory_flow(path):
    fig, ax = canvas(12, 5.6)
    ax.text(0.2, 5.35, 'Memory flow for one decoded token', fontsize=14, color=ORANGE, va='center')
    box(ax, 0.2, 4.0, 4.6, 1.0, 'Arm Cortex-A53 · 300 MHz', 'llama-server · HAL: start the job, convert, sample',
        size=14)
    box(ax, 7.2, 4.0, 4.6, 1.0, 'v4 A16Q4 engine · 250 MHz', 'One full forward pass per job', size=14)
    arrow(ax, 4.9, 4.4, 7.1, 4.4, color=ORANGE, dashed=True, both=True, lw=1.6)
    ax.text(6.0, 4.78, 'AXI-Lite · HPM0', ha='center', fontsize=11.5, color=ORANGE, weight='bold')
    ax.text(6.0, 4.55, 'Start job / poll status', ha='center', fontsize=10, color=INK)

    ax.add_patch(FancyBboxPatch((0.2, 0.55), 11.6, 1.45, boxstyle='round,pad=0,rounding_size=0.12', fc=GREY_FILL,
                                ec=GREY_EDGE, lw=1.2))
    ax.text(0.4, 1.83, 'Shared LPDDR4 · driver-allocated CMA buffers (soc_accel.ko)', fontsize=11.5, color=INK,
            weight='bold', va='center')
    ax.text(11.6, 1.83, 'Weights on HP1 · everything else on HP0 · 128-bit AXI4', fontsize=10, color=ORANGE,
            weight='bold', va='center', ha='right')
    box(ax, 0.35, 0.68, 3.65, 0.95, 'Logits buffer (X32, cacheable)', 'Engine writes · Arm reads', fill=BLUE_FILL,
        edge=BLUE_EDGE, color=BLUE, size=12, subsize=10, title_dy=0.14)
    box(ax, 4.17, 0.68, 3.65, 0.95, 'Q4_0 model image', 'Weights, norms, embedding · Arm writes once',
        fill=WHITE, size=12, subsize=10, title_dy=0.14)
    box(ax, 8.0, 0.68, 3.65, 0.95, '8-bit KV cache', 'Engine reads history · writes current KV', fill=KV_FILL,
        edge=KV_EDGE, color=RUST, size=12, subsize=10, title_dy=0.14)

    arrow(ax, 0.6, 2.05, 0.6, 3.95, color=BLUE)
    label(ax, 0.8, 3.15, 'READ LOGITS', 'After the engine finishes', BLUE)
    arrow(ax, 3.3, 3.95, 3.3, 2.05, color=RUST)
    label(ax, 3.5, 3.15, 'WRITE MODEL IMAGE', 'Once at model load', RUST)
    arrow(ax, 7.6, 2.05, 7.6, 3.95, color=BLUE)
    label(ax, 7.8, 3.15, 'READ MODEL + KV', 'Weights (HP1), prior KV (HP0)', BLUE)
    arrow(ax, 9.95, 3.95, 9.95, 2.05, color=RUST)
    label(ax, 10.1, 3.15, 'WRITE KV + LOGITS', '8-bit KV · logits', RUST)

    ax.text(0.2, 0.2, 'Per token:   1. Arm starts the job   →   2. Engine updates the KV cache and writes the logits'
            '   →   3. Arm reads the logits, picks the token and starts the next job', fontsize=11, color=INK,
            weight='bold', va='center')
    fig.savefig(path)
    plt.close(fig)


def accelerator_datapath(path):
    fig, ax = canvas(13, 5.4)
    ax.text(0.2, 5.15, 'Fixed-point data path, one job per token (Q4_0 weights × A16 activations, A8 KV cache)',
            fontsize=14, color=ORANGE, va='center')
    y, h = 2.95, 1.05
    box(ax, 0.2, y, 1.25, h, 'Token ID', None, size=13)
    arrow(ax, 1.5, y + h / 2, 1.85, y + h / 2)
    box(ax, 1.9, y, 1.55, h, 'Embedding', 'one Q4_0 row', size=13, subsize=10)
    arrow(ax, 3.5, y + h / 2, 3.85, y + h / 2)
    ax.add_patch(FancyBboxPatch((3.9, 2.6), 5.0, 2.05, boxstyle='round,pad=0,rounding_size=0.15', fc=GREY_FILL,
                                ec=GREY_EDGE, lw=1.2))
    ax.text(6.4, 4.4, 'Transformer layer × L  (L = 1 for gen-L1nm-ow8, up to 6)', ha='center', fontsize=12,
            color=INK, weight='bold')
    box(ax, 4.05, y - 0.15, 2.1, h + 0.3, 'Attention', 'RMSNorm · q/k/v · RoPE\nsoftmax over A8 KV\no + residual',
        fill=WHITE, size=13, subsize=9.5, title_dy=0.34)
    arrow(ax, 6.2, y + h / 2, 6.5, y + h / 2)
    box(ax, 6.55, y - 0.15, 2.2, h + 0.3, 'SwiGLU FFN', 'RMSNorm · gate/up\nSwiGLU · down\n+ residual', fill=WHITE,
        size=13, subsize=9.5, title_dy=0.34)
    arrow(ax, 8.95, y + h / 2, 9.3, y + h / 2)
    box(ax, 9.35, y, 2.05, h, 'Final norm +\noutput projection', None, size=12.5)
    arrow(ax, 11.45, y + h / 2, 11.8, y + h / 2)
    box(ax, 11.85, y, 1.0, h, 'Logits', None, fill=BLUE_FILL, edge=BLUE_EDGE, color=BLUE, size=13)

    box(ax, 4.05, 0.85, 7.35, 1.05, 'Shared Q4_0 × A16 GEMV (exact fixed point)',
        'every matrix of the token; results go straight into the next step\'s element work', fill=BLUE_FILL,
        edge=BLUE_EDGE, color=BLUE, size=13.5, subsize=10)
    for x in (5.1, 7.65, 10.37):
        arrow(ax, x, 1.95, x, 2.75 if x < 9 else 2.9, dashed=True, both=True, lw=1.6)
    box(ax, 0.2, 0.85, 3.25, 1.05, 'Weight reader → FIFO', 'm_axi_gmemw on HP1 · 1,024 beats,\nahead of the GEMVs',
        fill=WHITE, size=12.5, subsize=9.5, title_dy=0.2)
    arrow(ax, 3.5, 1.37, 4.0, 1.37)
    ax.text(0.2, 0.35, 'The KV cache, norms, embedding row and logits use the second master (m_axi_gmem, HP0). '
            'Bit exact with the golden engine at positions 0 to 511.', fontsize=10.5, color=INK, va='center')
    fig.savefig(path)
    plt.close(fig)


def software_flow(path):
    fig, ax = canvas(13, 5.0)
    ax.text(0.2, 4.75, 'One engine job per token · the Arm\'s work overlaps the job', fontsize=14, color=ORANGE,
            va='center')
    steps = [('llama-server', 'request · tokenize', GREY_FILL, GREY_EDGE, INK),
             ('llama_decode', 'engine mode · start\nor reuse the job', GREY_FILL, GREY_EDGE, INK),
             ('Engine token job', 'one full pass per token', BLUE_FILL, BLUE_EDGE, BLUE),
             ('HAL completion', 'logits → F32 with the\nNEON greedy pick', GREY_FILL, GREY_EDGE, INK),
             ('Streamed response', 'tokens sent in groups', GREY_FILL, GREY_EDGE, INK)]
    w, gap, y, h = 2.25, 0.33, 2.75, 1.3
    for i, (t, s, f, e, c) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        box(ax, x, y, w, h, t, s, fill=f, edge=e, color=c, size=13, subsize=10.5, title_dy=0.25)
        if i < len(steps) - 1:
            arrow(ax, x + w + 0.04, y + h / 2, x + w + gap - 0.04, y + h / 2)
    opts = [('Early job start', 'the token job starts before\nllama.cpp\'s bookkeeping'),
            ('Next-token prefetch', 'the greedy token\'s job starts\nbefore the server asks for it'),
            ('Fused NEON argmax', 'the maximum is found while\nthe logits are converted'),
            ('Grouped streaming', 'fewer, larger response\nchunks for the server to send')]
    w2 = (12.6 - 3 * 0.3) / 4
    for i, (t, s) in enumerate(opts):
        box(ax, 0.2 + i * (w2 + 0.3), 1.05, w2, 1.3, t, s, fill=BLUE_FILL, edge=BLUE_EDGE, color=BLUE, size=13,
            subsize=10.5, title_dy=0.25)
    ax.text(0.2, 0.5, 'A model without the engine\'s shapes, or no driver or bitstream at start-up: the stock '
            'llama.cpp CPU graph runs instead.', fontsize=10.5, color=INK, va='center')
    fig.savefig(path)
    plt.close(fig)


def hal_schedule(path):
    fig, ax = canvas(13, 5.2)
    ax.text(0.2, 4.95, 'One-time setup · one engine job per token', fontsize=14, color=ORANGE, va='center')
    cols = [('At load', GREY_FILL, GREY_EDGE, INK), ('Start', BLUE_FILL, BLUE_EDGE, BLUE),
            ('Run', BLUE_FILL, BLUE_EDGE, BLUE), ('Complete', BLUE_FILL, BLUE_EDGE, BLUE)]
    x0, cw, gap = 2.0, 2.65, 0.1
    for i, (t, f, e, c) in enumerate(cols):
        box(ax, x0 + i * (cw + gap), 4.05, cw, 0.55, t, None, fill=f, edge=e, color=c, size=13)
    for i in (1, 2):
        arrow(ax, x0 + i * (cw + gap) + cw + 0.005, 4.33, x0 + (i + 1) * (cw + gap) - 0.005, 4.33, lw=1.2)
    rows = [('Arm HAL', ['Driver allocates the image,\nKV cache and logits;\nHAL builds the image',
                         'Write token ID and position,\nstart; or reuse the\nprefetched job',
                         'Server bookkeeping,\nthen poll every 5 µs',
                         'DC CIVAC over the logits;\nconvert with the greedy pick;\nstart the next job']),
            ('v4 A16Q4', [None, 'Accept the token job', 'Run the forward pass', 'Return status']),
            ('Shared DDR', ['Model image\nwritten once', None,
                            'Read weights (HP1) + 8-bit KV\nWrite new KV + logits (HP0)', 'Arm reads the logits'])]
    rh, rgap = 1.05, 0.12
    for r, (name, cells) in enumerate(rows):
        y = 2.85 - r * (rh + rgap)
        box(ax, 0.2, y, 1.7, rh, name, None, size=13)
        for i, text in enumerate(cells):
            if text is None:
                continue
            x = x0 + i * (cw + gap)
            if r == 2 and i == 2:
                box(ax, x, y, cw, rh, fill=KV_FILL, edge=KV_EDGE)
                ax.text(x + cw / 2, y + rh / 2 + 0.17, 'Read weights (HP1) + 8-bit KV', ha='center', va='center',
                        fontsize=10.5, color=BLUE)
                ax.text(x + cw / 2, y + rh / 2 - 0.17, 'Write new KV + logits (HP0)', ha='center', va='center',
                        fontsize=10.5, color=RUST)
            elif r == 0 and i == 3:
                box(ax, x, y, cw, rh, text, fill=BLUE_FILL, edge=BLUE_EDGE, color=BLUE, size=10.5)
            else:
                box(ax, x, y, cw, rh, text, fill=WHITE, size=10.5, weight='normal')
    ax.text(0.2, 0.25, 'The next token\'s job starts as soon as its token is known, so the engine runs while the '
            'server does its own work.', fontsize=10.5, color=INK, va='center')
    fig.savefig(path)
    plt.close(fig)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    for name, draw in [('system_memory_flow', system_memory_flow), ('accelerator_datapath', accelerator_datapath),
                       ('software_flow', software_flow), ('hal_schedule', hal_schedule)]:
        draw(os.path.join(out, name + '.png'))


if __name__ == '__main__':
    main()
