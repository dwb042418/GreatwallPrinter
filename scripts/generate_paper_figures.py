#!/usr/bin/env python3
"""Reproduce all 7 PrintScope paper figures (PDF + 300 DPI PNG) from verified CSVs
in `results/eval_v5/` and `results/eval_v2_ref/`.

Unified palette: #4B91C2 (blue) & #DD5152 (red), zero yellow.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V5_DEFAULT = ROOT / "results" / "eval_v5"
V2_DEFAULT = ROOT / "results" / "eval_v2_ref"
OUT_DEFAULT = ROOT / "figures_out"

BLUE_MAIN  = "#4B91C2"
BLUE_DARK  = "#245274"
BLUE_LIGHT = "#9CC5E0"
BLUE_PALE  = "#EBF4FA"
RED_MAIN   = "#DD5152"
RED_DARK   = "#9E2A2B"
RED_LIGHT  = "#F09A9B"
RED_PALE   = "#FCEEEF"
SLATE_DARK = "#1B2836"
SLATE_MID  = "#5B6D7E"


def render_fig0_framework(out_dir: Path) -> None:
    ink = "#1B2430"
    slate = "#556475"
    dash = "#B8C3CF"
    gray_cell = "#E6ECF2"
    blue_dk = "#1F4E73"
    red_dk = "#9B2526"

    plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "stix", "figure.dpi": 300})
    fig, ax = plt.subplots(figsize=(11.4, 3.55))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 3.55)
    ax.axis("off")

    def panel_frame(x, y, w, h, num, title):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=ink, lw=0.95, zorder=1))
        hy = y + h - 0.31
        ax.plot([x, x + w], [hy, hy], color=ink, lw=0.75, zorder=2)
        approx_tw = len(title) * 0.088
        total_w = 0.22 + 0.08 + approx_tw
        bx = x + (w - total_w) / 2 + 0.11
        ax.add_patch(Circle((bx, hy + 0.155), 0.11, facecolor=blue_dk, edgecolor="none", zorder=3))
        ax.text(bx, hy + 0.153, str(num), ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="white", family="DejaVu Sans", zorder=4)
        ax.text(bx + 0.165, hy + 0.155, title, ha="left", va="center",
                fontsize=9.3, fontweight="bold", color=ink, zorder=4)

    def hdash(x0, x1, y):
        ax.plot([x0 + 0.06, x1 - 0.06], [y, y], color=dash, lw=0.75, ls="--", zorder=2)

    def arrow(x0, y0, x1, y1, col=ink, lw=1.0, ls="-", style="-|>", rad=0.0, z=6):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle=f"{style},head_width=2.1,head_length=3.0",
                                     color=col, linewidth=lw, linestyle=ls, zorder=z))

    def draw_cell_strip(x0, y0, n, cw, ch, colors, ec=slate, lw=0.45, hatches=None):
        for i in range(n):
            ht = hatches[i] if hatches else None
            ax.add_patch(Rectangle((x0 + i * cw, y0), cw, ch,
                                   facecolor=colors[i], edgecolor=ec, lw=lw, hatch=ht, zorder=4))

    panel_frame(0.03, 0.04, 2.55, 3.47, 1, "Dual-MFP telemetry")
    panel_frame(2.72, 0.04, 3.00, 3.47, 2, "Physics normalization")
    panel_frame(5.86, 0.04, 2.82, 3.47, 3, "Splits & ladder")
    panel_frame(8.82, 0.04, 2.55, 3.47, 4, "Tie-safe evaluation")
    arrow(2.59, 1.80, 2.71, 1.80, ink, 1.25)
    arrow(5.73, 1.80, 5.85, 1.80, ink, 1.25)
    arrow(8.69, 1.80, 8.81, 1.80, ink, 1.25)

    # Panel 1
    ax.scatter([0.17], [3.07], s=20, color=BLUE_MAIN, zorder=4)
    ax.text(0.25, 3.07, "Benign print/scan", ha="left", va="center", fontsize=7.8, fontweight="bold", color=blue_dk)
    ax.text(2.51, 3.07, "10 Hz", ha="right", va="center", fontsize=7.0, style="italic", color=slate)
    ax.plot([0.11, 2.51], [2.71, 2.71], color=ink, lw=0.7, zorder=3)
    b_h = [0.06, 0.16, 0.05, 0.27, 0.22, 0.06, 0.09, 0.28, 0.12, 0.05, 0.08, 0.19, 0.06, 0.09, 0.24, 0.11, 0.05, 0.08]
    for i, bh in enumerate(b_h):
        ax.add_patch(Rectangle((0.12 + i * 0.132, 2.71), 0.095, bh, facecolor=BLUE_MAIN, edgecolor="none", zorder=4))
    ax.scatter([0.17], [2.53], s=20, marker="^", color=RED_MAIN, zorder=4)
    ax.text(0.25, 2.53, "Malicious S1–S7 / T", ha="left", va="center", fontsize=7.8, fontweight="bold", color=red_dk)
    ax.plot([0.11, 2.51], [2.17, 2.17], color=ink, lw=0.7, zorder=3)
    m_h = [0.05, 0.28, 0.06, 0.05, 0.27, 0.07, 0.05, 0.29, 0.06, 0.05, 0.27, 0.06, 0.05, 0.28, 0.06, 0.05, 0.26, 0.05]
    for i, mh in enumerate(m_h):
        ax.add_patch(Rectangle((0.12 + i * 0.132, 2.17), 0.095, mh,
                               facecolor=RED_MAIN if mh > 0.15 else RED_LIGHT, edgecolor="none", zorder=4))
    ax.text(1.31, 2.04, "Equal-intensity workloads (19 scen.)", ha="center", va="center", fontsize=7.0, style="italic", color=slate)
    hdash(0.03, 2.58, 1.94)
    ax.text(1.31, 1.82, "Dual-architecture schemas", ha="center", va="center", fontsize=7.8, fontweight="bold", color=ink)
    ax.text(0.11, 1.60, "D1 (1C)", ha="left", va="center", fontsize=7.1, fontweight="bold", color=blue_dk)
    draw_cell_strip(0.72, 1.515, 11, 0.138, 0.17, [BLUE_MAIN]*8 + [blue_dk]*3, ec="white", lw=0.55)
    ax.text(2.52, 1.60, "49c", ha="right", va="center", fontsize=7.0, fontweight="bold", color=blue_dk)
    ax.text(0.11, 1.34, "D2 (4C)", ha="left", va="center", fontsize=7.1, fontweight="bold", color=red_dk)
    draw_cell_strip(0.72, 1.255, 11, 0.138, 0.17, [RED_MAIN]*8 + ["white"]*3, ec=slate, lw=0.45, hatches=[""]*8 + ["////"]*3)
    ax.text(2.52, 1.34, "38c", ha="right", va="center", fontsize=7.0, fontweight="bold", color=red_dk)
    ax.text(1.94, 1.14, "11 null (never 0)", ha="center", va="center", fontsize=6.6, style="italic", color=slate)
    hdash(0.03, 2.58, 1.05)
    ax.text(1.31, 0.94, "Synchronized views (10 s win.)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=ink)
    v_specs = [
        ("H", BLUE_MAIN, [blue_dk, BLUE_MAIN, BLUE_LIGHT, BLUE_MAIN, blue_dk, BLUE_LIGHT, BLUE_MAIN, blue_dk, BLUE_MAIN], "10 Hz"),
        ("N", blue_dk,   [BLUE_PALE, BLUE_MAIN, blue_dk, BLUE_LIGHT, BLUE_MAIN, BLUE_PALE, blue_dk, BLUE_LIGHT, BLUE_MAIN], "Flows"),
        ("P", slate,     [gray_cell, BLUE_LIGHT, gray_cell, slate, gray_cell, BLUE_LIGHT, gray_cell, slate, gray_cell], "RTT"),
        ("F", red_dk,    [RED_PALE]*9, "SHA"),
    ]
    for idx, (vc, vcol, vcols, tag) in enumerate(v_specs):
        yy = 0.70 - idx * 0.175
        ax.add_patch(Rectangle((0.11, yy), 0.21, 0.14, facecolor=vcol, edgecolor="none", zorder=4))
        ax.text(0.215, yy + 0.07, vc, ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", family="DejaVu Sans", zorder=5)
        draw_cell_strip(0.37, yy, 9, 0.19, 0.14, vcols, ec="white", lw=0.5)
        ax.text(2.52, yy + 0.07, tag, ha="right", va="center", fontsize=6.8, style="italic", color=slate)
    ax.plot([0.37, 2.08], [0.105, 0.105], color=red_dk, lw=1.05, zorder=4)
    ax.plot([0.37, 0.37], [0.075, 0.135], color=red_dk, lw=1.05, zorder=4)
    ax.plot([2.08, 2.08], [0.075, 0.135], color=red_dk, lw=1.05, zorder=4)
    ax.text(2.52, 0.105, "ns GT", ha="right", va="center", fontsize=6.8, fontweight="bold", color=red_dk)

    # Panel 2
    ax.text(3.43, 3.07, "Observer TX sub.", ha="center", va="center", fontsize=7.7, fontweight="bold", color=ink)
    ax.add_patch(Rectangle((2.81, 2.46), 0.25, 0.48, facecolor=BLUE_LIGHT, edgecolor=blue_dk, lw=0.75, zorder=3))
    ax.add_patch(Rectangle((2.81, 2.46), 0.25, 0.20, facecolor=RED_PALE, edgecolor=RED_MAIN, lw=0.75, hatch="////", zorder=4))
    ax.text(3.15, 2.70, "−", ha="center", va="center", fontsize=9.5, fontweight="bold", color=ink)
    ax.add_patch(Rectangle((3.24, 2.46), 0.24, 0.20, facecolor=RED_PALE, edgecolor=RED_MAIN, lw=0.75, hatch="////", zorder=3))
    ax.text(3.57, 2.70, "=", ha="center", va="center", fontsize=9.0, fontweight="bold", color=ink)
    ax.add_patch(Rectangle((3.66, 2.46), 0.24, 0.28, facecolor=BLUE_MAIN, edgecolor=blue_dk, lw=0.75, zorder=3))
    ax.text(2.935, 2.34, "Raw", ha="center", va="center", fontsize=6.7, color=slate)
    ax.text(3.36, 2.34, "Self", ha="center", va="center", fontsize=6.7, color=red_dk)
    ax.text(3.78, 2.34, r"$\tilde{r}_{\mathrm{tx}}$", ha="center", va="center", fontsize=7.6, color=blue_dk)
    ax.plot([4.02, 4.02], [2.29, 3.13], color=dash, lw=0.75, ls="--", zorder=2)
    ax.text(4.86, 3.07, "Core-count norm.", ha="center", va="center", fontsize=7.7, fontweight="bold", color=ink)
    ax.add_patch(Circle((4.37, 2.70), 0.25, facecolor=BLUE_PALE, edgecolor=BLUE_MAIN, lw=0.75, ls="--", zorder=2))
    ax.scatter([4.26, 4.35, 4.46], [2.80, 2.73, 2.81], s=16, color=blue_dk, zorder=4)
    ax.scatter([4.27, 4.39, 4.47], [2.58, 2.54, 2.62], s=16, marker="^", color=RED_MAIN, zorder=4)
    arrow(4.65, 2.70, 4.96, 2.70, ink, 1.05)
    ax.text(4.805, 2.83, r"$N_c$", ha="center", va="center", fontsize=7.6, style="italic", color=ink)
    ax.add_patch(Circle((5.28, 2.70), 0.25, facecolor=BLUE_PALE, edgecolor=blue_dk, lw=0.85, zorder=2))
    ax.scatter([5.18, 5.27, 5.37, 5.22, 5.34], [2.76, 2.69, 2.75, 2.61, 2.63], s=15, color=BLUE_MAIN, zorder=4)
    ax.scatter([5.54, 5.61], [2.84, 2.59], s=17, marker="^", color=RED_MAIN, zorder=4)
    ax.text(4.37, 2.34, "Diluted", ha="center", va="center", fontsize=6.7, style="italic", color=slate)
    ax.text(5.29, 2.34, r"$a_{\mathrm{core}}, u_{\mathrm{core}}$", ha="center", va="center", fontsize=7.3, color=blue_dk)
    hdash(2.72, 5.72, 2.22)
    ax.text(4.22, 2.09, r"Sub-window framing $\tilde{l}_{90}$ (UDP de-masking)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=ink)
    ax.plot([2.80, 4.30], [1.41, 1.41], color=ink, lw=0.7, zorder=3)
    tick_h = [0.14, 0.15, 0.13, 0.48, 0.15, 0.14, 0.49, 0.14, 0.13, 0.15, 0.14, 0.15]
    for i, th in enumerate(tick_h):
        ax.add_patch(Rectangle((2.82 + i * 0.123, 1.41), 0.088, th,
                               facecolor=RED_MAIN if th > 0.30 else BLUE_LIGHT, edgecolor="none", zorder=4))
    ax.plot([2.80, 4.30], [1.62, 1.62], color=slate, lw=0.9, ls=":", zorder=5)
    ax.text(4.32, 1.62, "mean", ha="left", va="center", fontsize=6.5, style="italic", color=slate)
    ax.plot([2.80, 4.30], [1.88, 1.88], color=red_dk, lw=1.05, ls="--", zorder=5)
    ax.text(4.32, 1.88, r"$q_{90}$", ha="left", va="center", fontsize=7.4, fontweight="bold", color=red_dk)
    ax.text(3.55, 1.29, "10 Hz per-tick lengths", ha="center", va="center", fontsize=6.6, style="italic", color=slate)
    arrow(4.60, 1.69, 4.78, 1.69, ink, 1.05)
    draw_cell_strip(4.82, 1.75, 3, 0.275, 0.175, [BLUE_PALE, BLUE_MAIN, BLUE_PALE], ec=blue_dk, lw=0.6)
    ax.text(5.23, 1.98, "Benign spike → 199 B", ha="center", va="center", fontsize=6.3, color=blue_dk)
    ax.text(5.23, 1.838, "med3", ha="center", va="center", fontsize=6.3, fontweight="bold", color=ink, zorder=5)
    draw_cell_strip(4.82, 1.43, 3, 0.275, 0.175, [RED_MAIN, RED_MAIN, RED_MAIN], ec=red_dk, lw=0.6)
    ax.text(5.23, 1.66, "UDP burst → 451 B", ha="center", va="center", fontsize=6.3, color=red_dk)
    ax.text(5.23, 1.518, "med3", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white", zorder=5)
    ax.text(5.23, 1.29, "Impulse-free", ha="center", va="center", fontsize=6.6, style="italic", color=slate)
    hdash(2.72, 5.72, 1.18)
    ax.text(3.43, 1.05, r"Bounded $\mathrm{JS}\in[0,1]$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=ink)
    gx = np.linspace(2.81, 4.05, 60)
    yq = 0.28 + 0.65 * np.exp(-((gx - 3.20) / 0.17) ** 2)
    yp = 0.28 + 0.59 * np.exp(-((gx - 3.67) / 0.19) ** 2)
    ax.fill_between(gx, 0.28, yq, color=BLUE_MAIN, alpha=0.30, zorder=3)
    ax.plot(gx, yq, color=blue_dk, lw=1.15, zorder=4)
    ax.fill_between(gx, 0.28, yp, color=RED_MAIN, alpha=0.30, zorder=3)
    ax.plot(gx, yp, color=red_dk, lw=1.15, zorder=4)
    ax.plot([2.80, 4.06], [0.28, 0.28], color=ink, lw=0.75, zorder=4)
    ax.text(3.20, 0.52, r"$Q$", ha="center", va="center", fontsize=8.0, color=blue_dk, zorder=5)
    ax.text(3.67, 0.52, r"$P$", ha="center", va="center", fontsize=8.0, color=red_dk, zorder=5)
    ax.text(3.43, 0.14, "16-bin shared support", ha="center", va="center", fontsize=6.5, style="italic", color=slate)
    ax.plot([4.17, 4.17], [0.10, 1.12], color=dash, lw=0.75, ls="--", zorder=2)
    ax.text(4.95, 1.05, r"Causal 60 s $p_{60\mathrm{s}}$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=ink)
    draw_cell_strip(4.28, 0.50, 6, 0.222, 0.26, [BLUE_PALE, BLUE_LIGHT, BLUE_MAIN, BLUE_MAIN, RED_LIGHT, RED_MAIN], ec=ink, lw=0.55)
    arrow(4.28, 0.85, 5.61, 0.85, blue_dk, 1.05)
    ax.text(4.39, 0.36, r"$w{-}5$", ha="center", va="center", fontsize=6.9, color=slate)
    ax.text(4.95, 0.36, r"$\cdots$", ha="center", va="center", fontsize=7.5, color=slate)
    ax.text(5.50, 0.36, r"$w$", ha="center", va="center", fontsize=6.9, color=slate)
    ax.text(4.95, 0.14, "Trailing 6-window mean", ha="center", va="center", fontsize=6.5, style="italic", color=slate)

    # Panel 3
    ax.text(7.27, 3.07, "Chronological splits (zero shuffle)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=ink)
    ax.text(5.93, 2.77, "D1", ha="left", va="center", fontsize=7.6, fontweight="bold", color=blue_dk)
    ax.add_patch(Rectangle((6.21, 2.64), 0.62, 0.26, facecolor=BLUE_PALE, edgecolor=blue_dk, lw=0.75, zorder=3))
    ax.text(6.52, 2.77, "Cal (SHA)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=blue_dk, zorder=4)
    ax.add_patch(Rectangle((6.87, 2.64), 0.82, 0.26, facecolor=BLUE_LIGHT, edgecolor=blue_dk, lw=0.75, zorder=3))
    ax.text(7.28, 2.77, "Train", ha="center", va="center", fontsize=6.9, fontweight="bold", color=ink, zorder=4)
    ax.add_patch(Rectangle((7.73, 2.64), 0.87, 0.26, facecolor=BLUE_MAIN, edgecolor=blue_dk, lw=0.75, zorder=3))
    ax.text(8.165, 2.77, "P1 (4d)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=4)
    ax.text(5.93, 2.13, "D2", ha="left", va="center", fontsize=7.6, fontweight="bold", color=red_dk)
    ax.add_patch(Rectangle((6.21, 2.00), 1.12, 0.26, facecolor=RED_PALE, edgecolor=red_dk, lw=0.75, zorder=3))
    ax.text(6.77, 2.13, "Day 1 (Ben.)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=red_dk, zorder=4)
    ax.add_patch(Rectangle((7.39, 2.00), 1.21, 0.26, facecolor=RED_MAIN, edgecolor=red_dk, lw=0.75, zorder=3))
    ax.text(7.995, 2.13, "Day 2–3 Test", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=4)
    arrow(7.30, 2.63, 7.82, 2.27, red_dk, 1.1, ls="--", style="<|-|>")
    ax.text(7.72, 2.46, "P2↔rev", ha="left", va="center", fontsize=6.8, fontweight="bold", color=red_dk,
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.88), zorder=7)
    arrow(6.92, 2.27, 7.52, 2.27, BLUE_MAIN, 1.15, rad=-0.38)
    ax.text(6.88, 2.47, "P3 (Rec.)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=blue_dk, zorder=7)
    hdash(5.86, 8.68, 1.90)
    ax.text(7.27, 1.77, "Feature-matched ladder (10 models)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=ink)
    ax.text(6.19, 1.62, r"$\mathbf{z}(w)\!\in\!\mathbb{R}^{13}$", ha="center", va="center", fontsize=6.6, color=ink)
    vec_groups = [
        (1.13, 0.39, [blue_dk, BLUE_MAIN, BLUE_LIGHT, BLUE_MAIN], "8 H", blue_dk),
        (0.92, 0.17, [BLUE_PALE], "JS", BLUE_MAIN),
        (0.54, 0.34, [slate, BLUE_LIGHT, blue_dk], "3 N", slate),
        (0.16, 0.34, [RED_LIGHT, RED_MAIN, red_dk], "60s", red_dk),
    ]
    ax.plot([5.96, 5.93, 5.93, 5.96], [1.54, 1.54, 0.14, 0.14], color=ink, lw=0.85, zorder=4)
    ax.plot([6.42, 6.45, 6.45, 6.42], [1.54, 1.54, 0.14, 0.14], color=ink, lw=0.85, zorder=4)
    for gy0, gh, gcols, glbl, gtc in vec_groups:
        ch = gh / len(gcols)
        for ci, gc in enumerate(gcols):
            ax.add_patch(Rectangle((5.98, gy0 + ci * ch), 0.17, ch - 0.015, facecolor=gc, edgecolor="white", lw=0.45, zorder=4))
        ax.text(6.19, gy0 + gh / 2, glbl, ha="left", va="center", fontsize=6.1, fontweight="bold", color=gtc, zorder=5)
    ax.add_patch(FancyBboxPatch((6.66, 1.32), 1.94, 0.34, boxstyle="round,pad=0.0,rounding_size=0.03", facecolor=gray_cell, edgecolor=slate, lw=0.7, zorder=3))
    ax.text(6.74, 1.49, "L0–L2", ha="left", va="center", fontsize=7.2, fontweight="bold", color=ink, zorder=4)
    ax.text(8.53, 1.49, "Rule, EWMA, CUSUM, JS", ha="right", va="center", fontsize=6.5, color=slate, zorder=4)
    ax.add_patch(FancyBboxPatch((6.66, 0.92), 1.94, 0.35, boxstyle="round,pad=0.0,rounding_size=0.03", facecolor=BLUE_PALE, edgecolor=blue_dk, lw=1.05, zorder=3))
    ax.text(6.74, 1.095, "L2+", ha="left", va="center", fontsize=7.6, fontweight="bold", color=blue_dk, zorder=4)
    for a in np.linspace(0, 2*np.pi, 6, endpoint=False):
        ax.plot([7.22, 7.22 + 0.095*np.cos(a)], [1.095, 1.095 + 0.085*np.sin(a)], color=BLUE_MAIN, lw=0.85, zorder=4)
    ax.add_patch(Circle((7.22, 1.095), 0.027, facecolor=blue_dk, edgecolor="none", zorder=5))
    ax.text(8.53, 1.095, "On-device (1.89 KB)", ha="right", va="center", fontsize=6.7, fontweight="bold", color=blue_dk, zorder=4)
    ax.add_patch(FancyBboxPatch((6.66, 0.52), 1.94, 0.35, boxstyle="round,pad=0.0,rounding_size=0.03", facecolor="white", edgecolor=slate, lw=0.75, zorder=3))
    ax.text(6.74, 0.695, "L3a–c", ha="left", va="center", fontsize=7.2, fontweight="bold", color=ink, zorder=4)
    tx, ty = 7.36, 0.78
    ax.plot([tx, tx - 0.085], [ty, ty - 0.085], color=blue_dk, lw=0.8, zorder=4)
    ax.plot([tx, tx + 0.085], [ty, ty - 0.085], color=blue_dk, lw=0.8, zorder=4)
    ax.plot([tx - 0.085, tx - 0.13], [ty - 0.085, ty - 0.17], color=blue_dk, lw=0.75, zorder=4)
    ax.plot([tx - 0.085, tx - 0.04], [ty - 0.085, ty - 0.17], color=blue_dk, lw=0.75, zorder=4)
    for nx, ny, nc in [(tx, ty, blue_dk), (tx-0.085, ty-0.085, BLUE_MAIN), (tx+0.085, ty-0.085, RED_MAIN),
                       (tx-0.13, ty-0.17, BLUE_LIGHT), (tx-0.04, ty-0.17, RED_LIGHT)]:
        ax.add_patch(Circle((nx, ny), 0.024, facecolor=nc, edgecolor="white", lw=0.3, zorder=5))
    ax.text(8.53, 0.695, "IF, OC-SVM, MLP", ha="right", va="center", fontsize=6.6, color=slate, zorder=4)
    ax.add_patch(FancyBboxPatch((6.66, 0.11), 1.94, 0.36, boxstyle="round,pad=0.0,rounding_size=0.03", facecolor=RED_PALE, edgecolor=red_dk, lw=0.95, zorder=3))
    ax.text(6.74, 0.29, "L3d", ha="left", va="center", fontsize=7.4, fontweight="bold", color=red_dk, zorder=4)
    for gi in range(3):
        gx0 = 7.16 + gi * 0.37
        ax.add_patch(FancyBboxPatch((gx0, 0.18), 0.27, 0.22, boxstyle="round,pad=0.0,rounding_size=0.02", facecolor="white", edgecolor=red_dk, lw=0.7, zorder=4))
        ax.text(gx0 + 0.135, 0.29, "GRU", ha="center", va="center", fontsize=5.7, fontweight="bold", color=red_dk, family="DejaVu Sans", zorder=5)
        if gi < 2:
            arrow(gx0 + 0.275, 0.29, gx0 + 0.365, 0.29, red_dk, 0.8)
    ax.text(8.54, 0.29, "Seq.", ha="right", va="center", fontsize=6.5, style="italic", color=red_dk, zorder=4)
    ax.plot([6.54, 6.54], [0.29, 1.49], color=ink, lw=0.9, zorder=4)
    ax.plot([6.46, 6.54], [0.84, 0.84], color=ink, lw=0.9, zorder=4)
    for ty_i in [1.49, 1.095, 0.695, 0.29]:
        arrow(6.54, ty_i, 6.65, ty_i, ink, 0.9)

    # Panel 4
    ax.text(10.095, 3.07, "Tie-safe FP-budget cutoff", ha="center", va="center", fontsize=7.7, fontweight="bold", color=ink)
    sx_f = np.linspace(8.92, 11.27, 60)
    sy_f = 2.52 + 0.38 * np.exp(-((sx_f - 9.52) / 0.44) ** 2)
    ax.fill_between(sx_f[sx_f <= 10.30], 2.52, sy_f[sx_f <= 10.30], color=BLUE_PALE, alpha=0.9, zorder=2)
    ax.add_patch(Rectangle((10.30, 2.52), 0.97, 0.42, facecolor=RED_PALE, edgecolor="none", alpha=0.85, zorder=2))
    ax.plot(sx_f, sy_f, color=BLUE_LIGHT, lw=0.8, zorder=3)
    ax.plot([8.92, 11.27], [2.52, 2.52], color=ink, lw=0.8, zorder=3)
    ax.scatter([9.02, 9.18, 9.34, 9.52, 9.52, 9.52, 9.74, 9.93, 10.14],
               [2.52, 2.52, 2.52, 2.52, 2.61, 2.70, 2.52, 2.52, 2.52],
               s=17, color=BLUE_MAIN, edgecolor="white", lw=0.35, zorder=5)
    ax.scatter([10.46, 10.67, 10.89, 11.12], [2.52]*4, s=24, marker="^", color=RED_MAIN, edgecolor="white", lw=0.35, zorder=5)
    ax.plot([10.30, 10.30], [2.42, 2.96], color=red_dk, lw=1.15, ls="--", zorder=4)
    ax.text(9.52, 2.78, "tie block", ha="center", va="bottom", fontsize=6.3, style="italic", color=blue_dk, zorder=6)
    ax.text(10.79, 2.74, "Alert zone", ha="center", va="center", fontsize=6.7, fontweight="bold", color=red_dk, zorder=6)
    ax.text(10.30, 2.34, r"$\tau_B$ (1 & 10 FP/h)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=red_dk)
    hdash(8.82, 11.37, 2.22)
    ax.text(10.095, 2.09, "Lifecycle stage recall (D2)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=ink)
    ax.add_patch(Rectangle((8.93, 1.93), 0.11, 0.075, facecolor=RED_LIGHT, edgecolor="none", zorder=4))
    ax.text(9.07, 1.968, "L2", ha="left", va="center", fontsize=6.0, color=slate)
    ax.add_patch(Rectangle((9.30, 1.93), 0.11, 0.075, facecolor=blue_dk, edgecolor="none", zorder=4))
    ax.text(9.44, 1.968, "L2+", ha="left", va="center", fontsize=6.0, fontweight="bold", color=blue_dk)
    st_labels = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
    l2_rec  = [0.94, 0.78, 0.53, 0.03, 0.81, 0.51, 0.36]
    l2p_rec = [0.94, 0.74, 0.88, 0.94, 0.79, 1.00, 0.36]
    ax.plot([8.91, 11.27], [1.35, 1.35], color=ink, lw=0.7, zorder=3)
    for i, (sl, r0, r1) in enumerate(zip(st_labels, l2_rec, l2p_rec)):
        bx = 8.97 + i * 0.33
        ax.add_patch(Rectangle((bx, 1.35), 0.115, r0 * 0.54, facecolor=RED_LIGHT if r0 < 0.55 else BLUE_LIGHT, edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((bx + 0.12, 1.35), 0.115, r1 * 0.54, facecolor=blue_dk if r1 > 0.7 else RED_MAIN, edgecolor="none", zorder=4))
        ax.text(bx + 0.117, 1.26, sl, ha="center", va="center", fontsize=6.4, fontweight="bold", color=ink)
    ax.text(10.82, 1.968, "UDP rescued", ha="center", va="center", fontsize=6.1, fontweight="bold", color=blue_dk)
    arrow(10.45, 1.965, 10.18, 1.88, blue_dk, 0.85)
    ax.text(11.09, 1.65, "T04\nlimit", ha="center", va="center", fontsize=5.7, style="italic", color=red_dk)
    hdash(8.82, 11.37, 1.16)
    ax.text(10.095, 1.04, "Embedded Pareto frontier", ha="center", va="center", fontsize=7.6, fontweight="bold", color=ink)
    ax.plot([9.06, 9.06, 11.24], [0.95, 0.25, 0.25], color=ink, lw=0.8, zorder=3)
    ax.add_patch(Rectangle((9.07, 0.26), 0.70, 0.68, facecolor=BLUE_PALE, edgecolor="none", alpha=0.80, zorder=2))
    ax.plot([9.77, 9.77], [0.25, 0.94], color=BLUE_MAIN, lw=0.8, ls=":", zorder=3)
    ax.text(9.42, 0.35, "On-device", ha="center", va="center", fontsize=6.1, style="italic", color=blue_dk, zorder=4)
    ax.plot([9.44, 10.00, 10.48], [0.73, 0.81, 0.88], color=blue_dk, lw=1.0, ls="--", zorder=4)
    ax.scatter([9.44], [0.73], s=36, marker="s", color=BLUE_MAIN, edgecolor=ink, lw=0.55, zorder=5)
    ax.text(9.38, 0.82, "L2+", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=blue_dk)
    ax.scatter([10.00], [0.81], s=28, marker="o", color=slate, edgecolor="white", lw=0.45, zorder=5)
    ax.text(10.00, 0.67, "OCSVM", ha="center", va="top", fontsize=6.1, color=slate)
    ax.scatter([10.48], [0.88], s=38, marker="^", color=RED_MAIN, edgecolor=ink, lw=0.55, zorder=5)
    ax.text(10.86, 0.87, "GRU-AE", ha="center", va="center", fontsize=6.7, fontweight="bold", color=red_dk)
    ax.scatter([11.08], [0.51], s=24, marker="x", color=slate, lw=1.1, zorder=5)
    ax.text(11.08, 0.39, "IF", ha="center", va="center", fontsize=6.2, color=slate)
    ax.text(10.15, 0.13, "Model size (log KB)", ha="center", va="center", fontsize=6.6, style="italic", color=slate)
    ax.text(8.93, 0.60, "AUPRC", ha="center", va="center", fontsize=6.5, style="italic", color=slate, rotation=90)

    fig.tight_layout(pad=0.02)
    fig.savefig(out_dir / "fig0_framework.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig0_framework.pdf", bbox_inches="tight")
    plt.close(fig)


def render_experiment_figures(v5_dir: Path, v2_dir: Path, out_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#4A5A6A",
        "axes.linewidth": 0.85,
        "xtick.color": SLATE_DARK,
        "ytick.color": SLATE_DARK,
        "text.color": SLATE_DARK,
    })

    # Fig 1: Bidirectional cross-device AUPRC & TPR@1FP/h
    t1_rows = list(csv.DictReader((v5_dir / "table1_v5_fair_ladder.csv").open(encoding="utf-8")))
    lut1 = {(r["regime"], r["method"]): r for r in t1_rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.85))
    methods = [
        "L0_naive_rule", "L1_ewma", "L1_cusum", "L2_js_fusion",
        "L2p_core_mw", "L3_isolation_forest", "L3b_ocsvm", "L3c_mlp_ae", "L3d_gru_ae"
    ]
    mlabs = ["L0", "EWMA", "CUSUM", "L2", "L2+", "IF", "OCSVM", "MLP", "GRU"]
    regs_f1 = [
        ("D1_multiday_p1", "D1 Multi-Day (P1)", BLUE_DARK),
        ("D2_day23_zs", "D1->D2 ZS (P2)", RED_LIGHT),
        ("D2_day23_recal", "D1->D2 Recal (P3)", BLUE_MAIN),
        ("D1_multiday_rev_zs", "D2->D1 ZS (P2-rev)", RED_MAIN),
    ]
    x = np.arange(len(methods))
    w = 0.20
    for panel_ax, mk, ylab, title_txt in [
        (ax1, "AUPRC", "AUPRC", "(a) Bidirectional AUPRC (Feature-Matched)"),
        (ax2, "TPR@1FP/h", "TPR @ 1 FP/h", "(b) Strict Low-FPR Recall (1 FP/h)"),
    ]:
        for j, (reg, lab, col) in enumerate(regs_f1):
            vals = [float(lut1[(reg, m)][mk]) for m in methods]
            panel_ax.bar(x + (j - 1.5) * w, vals, width=w, label=lab, color=col, edgecolor="white", linewidth=0.35, zorder=3)
        panel_ax.set_xticks(x)
        panel_ax.set_xticklabels(mlabs, fontsize=7.0)
        panel_ax.set_ylim(0, 1.05 if mk == "AUPRC" else 0.80)
        panel_ax.set_ylabel(ylab, fontsize=7.8)
        panel_ax.set_title(title_txt, fontsize=8.3, fontweight="bold")
        panel_ax.grid(axis="y", linestyle="--", alpha=0.32, color=SLATE_MID, zorder=0)
        panel_ax.tick_params(axis="y", labelsize=7.2)
    ax1.axhline(0.747, color=SLATE_MID, linestyle="--", linewidth=0.85, alpha=0.85, zorder=4)
    ax1.text(-0.42, 0.768, "D2 rand (0.75)", ha="left", va="bottom", fontsize=6.0, fontweight="bold", color=SLATE_MID,
             bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)
    ax1.axhline(0.535, color=BLUE_DARK, linestyle=":", linewidth=0.85, alpha=0.85, zorder=4)
    ax1.text(-0.42, 0.552, "D1 rand (0.53)", ha="left", va="bottom", fontsize=6.0, fontweight="bold", color=BLUE_DARK,
             bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=7.3)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.2)
    fig.savefig(out_dir / "fig1_cross_device_auprc.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig1_cross_device_auprc.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Single-column lifecycle stage recall heatmap
    t4_rows = list(csv.DictReader((v5_dir / "table4_stage_scenario_v5.csv").open(encoding="utf-8")))
    lut4 = {(r["regime"], r["method"], r["group_type"], r["group"]): r for r in t4_rows}
    stages = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]
    cols_h = [
        ("D1_test_day8",   "L2p_core_mw",  "L2+", "recall@10FP/h"),
        ("D2_day23_zs",    "L2_js_fusion", "L2",  "recall@10FP/h"),
        ("D2_day23_zs",    "L2p_core_mw",  "L2+", "recall@10FP/h"),
        ("D2_day23_zs",    "L3d_gru_ae",   "GRU", "recall@10FP/h"),
        ("D2_day23_recal", "L2_js_fusion", "L2",  "recall@10FP/h"),
        ("D2_day23_recal", "L2p_core_mw",  "L2+", "recall@10FP/h"),
        ("D2_day23_recal", "L3d_gru_ae",   "GRU", "recall@10FP/h"),
    ]
    mat = np.zeros((len(stages), len(cols_h)))
    for i, st in enumerate(stages):
        for j, (reg, m, _, colk) in enumerate(cols_h):
            rec = lut4.get((reg, m, "stage", st), {}).get(colk)
            mat[i, j] = float(rec) if rec is not None else np.nan
    cmap_rb = LinearSegmentedColormap.from_list(
        "topvenue_rwb",
        [(0.0, "#C93B3D"), (0.25, "#F2AEAE"), (0.50, "#F8FAFC"), (0.75, "#9BC4E2"), (1.0, "#245C88")]
    )
    fig, ax = plt.subplots(figsize=(3.85, 2.85))
    im = ax.imshow(mat, cmap=cmap_rb, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(cols_h)))
    ax.set_xticklabels([c[2] for c in cols_h], fontsize=7.6, fontweight="bold")
    ax.set_yticks(np.arange(len(stages)))
    ax.set_yticklabels(["S1 Recon", "S2 InitAcc", "S3 Deliv.", "S4 C2", "S5 Persist", "S6 Lat/Exf", "S7 Impact"],
                       fontsize=7.6, fontweight="bold")
    for i in range(len(stages)):
        for j in range(len(cols_h)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if (v <= 0.12 or v >= 0.88) else SLATE_DARK, fontsize=7.6, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, len(cols_h), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(stages), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axvline(0.5, color=SLATE_DARK, linewidth=1.4)
    ax.axvline(3.5, color=SLATE_DARK, linewidth=1.4)
    ax.text(0.0, -0.72, "D1", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=BLUE_DARK)
    ax.text(2.0, -0.72, "D2 Zero-Shot", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=RED_DARK)
    ax.text(5.0, -0.72, "D2 Recalibrated", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=BLUE_DARK)
    ax.plot([-0.42, 0.42], [-0.58, -0.58], color=BLUE_DARK, lw=1.2, clip_on=False)
    ax.plot([0.58, 3.42], [-0.58, -0.58], color=RED_DARK, lw=1.2, clip_on=False)
    ax.plot([3.58, 6.42], [-0.58, -0.58], color=BLUE_DARK, lw=1.2, clip_on=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label("Recall @ 10 FP/h", fontsize=7.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=7.0)
    fig.tight_layout(pad=0.30)
    fig.subplots_adjust(top=0.88)
    fig.savefig(out_dir / "fig2_stage_recall_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig2_stage_recall_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: E5 multi-view ablation
    e5_rows = list(csv.DictReader((v5_dir / "table_e5_ablation_v5.csv").open(encoding="utf-8")))
    lut3 = {(r["regime"], r["subset"]): r for r in e5_rows}
    plot_subs = [
        ("H_only", "H Only"), ("N_coarse_bytes", "N Bytes"), ("N_rich_flows", "N Rich"),
        ("P_only", "P Only"), ("F_only", "F Only"), ("CaseC_coarse", "Case C\n(Bytes)"),
        ("CaseC_rich", "Case C\n(Rich)"), ("H+N_rich+P+F_Full", "Full\n(All 4)"),
    ]
    reg3_cfg = [
        ("D1_test_day8", "D1 Test (P1)", BLUE_DARK),
        ("D2_day23_zs", "D2 Day2-3 ZS (P2)", RED_MAIN),
        ("D2_day23_recal", "D2 Day2-3 Recal (P3)", BLUE_MAIN),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.75))
    x3 = np.arange(len(plot_subs))
    w3 = 0.25
    for ax, mk, ylab, ttl in [
        (ax1, "AUPRC", "AUPRC", "(a) E5 Multi-View Ablation: AUPRC"),
        (ax2, "AUROC", "AUROC", "(b) E5 Multi-View Ablation: AUROC"),
    ]:
        for j, (reg, lab, col) in enumerate(reg3_cfg):
            vals = [float(lut3[(reg, sk)][mk]) for sk, _ in plot_subs]
            ax.bar(x3 + (j - 1) * w3, vals, width=w3, label=lab, color=col, edgecolor="white", linewidth=0.35, zorder=3)
        ax.set_xticks(x3)
        ax.set_xticklabels([sl for _, sl in plot_subs], fontsize=6.7)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel(ylab, fontsize=7.8)
        ax.set_title(ttl, fontsize=8.3, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.32, color=SLATE_MID, zorder=0)
        ax.tick_params(axis="y", labelsize=7.2)
    ax2.axhline(0.50, color=SLATE_MID, linestyle="--", linewidth=0.85, alpha=0.85, zorder=4)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=7.4)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.2)
    fig.savefig(out_dir / "fig3_view_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig3_view_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: E6 evasion & benign compression dumbbell
    t5_rows = list(csv.DictReader((v2_dir / "table5_benign_fp_attribution.csv").open(encoding="utf-8")))
    lut5 = {(r["regime"], r["method"], r["benign_scenario"]): r for r in t5_rows}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.00), gridspec_kw={"width_ratios": [1.12, 1.0]})
    t_specs = [
        ("NEW-A08", "A08 (Base DoS)"), ("T03", "T03 (Conc. Print)"),
        ("T01", "T01 (Kill Coll.)"), ("T02", "T02 (Forge /proc)"), ("T04", "T04 (Low & Slow)"),
    ]
    y_pos = np.arange(len(t_specs))
    bh = 0.18
    ax1.axhspan(3.55, 4.45, color=RED_PALE, alpha=0.65, zorder=0)
    for j, (m, lab, col) in enumerate([
        ("L2_js_fusion", "L2", BLUE_LIGHT), ("L2p_core_mw", "L2+", BLUE_MAIN),
        ("L3b_ocsvm", "OC-SVM", RED_MAIN), ("L3d_gru_ae", "GRU-AE", BLUE_DARK),
    ]):
        vals = [float(lut4.get(("D2_day23_recal", m, "scenario", tn), {}).get("recall@10FP/h") or 0.0) for tn, _ in t_specs]
        bars = ax1.barh(y_pos + (j - 1.5) * bh, vals, height=bh, label=lab, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        for b, v in zip(bars, vals):
            ax1.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                     ha="left", va="center", fontsize=6.1, color=SLATE_DARK, fontweight="bold" if v >= 0.78 else "normal")
    ax1.text(0.99, 4.02, "Telemetry Limit\n(<=0.05 all families)", ha="right", va="center", fontsize=6.4, fontweight="bold",
             color=RED_DARK, bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=RED_MAIN, lw=0.75))
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in t_specs], fontsize=7.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.14)
    ax1.set_xlabel("Recall @ 10 FP/h (D2 Recalibrated)", fontsize=7.7)
    ax1.set_title("(a) E6 Evasion Resilience (D2 Recal)", fontsize=8.3, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.32, color=SLATE_MID, zorder=0)
    ax1.tick_params(axis="x", labelsize=7.2)
    ax1.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.48, -0.20), fontsize=7.1, handlelength=1.2, columnspacing=1.0)

    b_specs = [("B02", "B02\nPrint20p"), ("B03", "B03\nScan"), ("B05", "B05\nWebPoll"), ("B07", "B07\nConcPrt"), ("B08", "B08\nLightPrt")]
    xb = np.arange(len(b_specs))
    p99_zs = [float(lut5.get(("D2_day23_zero_shot", "L2_js_fusion", b), {}).get("p99_score", 0.0)) for b, _ in b_specs]
    p99_rc = [float(lut5.get(("D2_day23_recal_op_only", "L2_js_fusion", b), {}).get("p99_score", 0.0)) for b, _ in b_specs]
    ax2.axhline(1.041, color=BLUE_DARK, linestyle="--", linewidth=1.0, alpha=0.85, zorder=2)
    ax2.text(2.50, 1.12, "Day-1 tau_fix (1.04)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=BLUE_DARK,
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=4)
    for i, (yz, yr) in enumerate(zip(p99_zs, p99_rc)):
        ax2.annotate("", xy=(i, yr + 0.12), xytext=(i, yz - 0.12),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color=SLATE_MID, lw=1.35), zorder=3)
        ax2.text(i + 0.08, (yz + yr) / 2, f"-{int(round((1.0 - yr / yz) * 100))}%", ha="left", va="center",
                 fontsize=6.5, fontweight="bold", color=RED_DARK)
    ax2.scatter(xb, p99_zs, s=56, color=RED_MAIN, edgecolor="white", linewidth=0.9, zorder=5, label="Zero-Shot p99 (D1 cal)")
    ax2.scatter(xb, p99_rc, s=56, color=BLUE_MAIN, edgecolor="white", linewidth=0.9, marker="s", zorder=5, label="Recalibrated p99 (D2 Day 1)")
    for i, (yz, yr) in enumerate(zip(p99_zs, p99_rc)):
        ax2.text(i, yz + 0.14, f"{yz:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=RED_DARK)
        ax2.text(i, yr - 0.15, f"{yr:.2f}", ha="center", va="top", fontsize=7.0, fontweight="bold", color=BLUE_DARK)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in b_specs], fontsize=7.1, fontweight="bold")
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(0.0, 3.85)
    ax2.set_ylabel("L2 Benign Score (99th Percentile)", fontsize=7.7)
    ax2.set_title("(b) Benign Score Compression (Day-1 Recal)", fontsize=8.3, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.32, color=SLATE_MID, zorder=0)
    ax2.tick_params(axis="y", labelsize=7.2)
    ax2.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.48, -0.20), fontsize=7.0, handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(w_pad=1.5)
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(out_dir / "fig4_tamper_retention_and_fp.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig4_tamper_retention_and_fp.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Cross-architecture feature shift axes
    t6_rows = list(csv.DictReader((v2_dir / "table6_cross_arch_feature_shift.csv").open(encoding="utf-8")))
    rows_s = sorted(t6_rows, key=lambda r: abs(float(r["q999_shift_in_D1_scales"])), reverse=True)
    ax_names = [f"{r['axis']} (const 0)" if r["axis"] == "f_sha_changed" else r["axis"] for r in rows_s]
    med_sh = [float(r["median_shift_in_D1_scales"]) for r in rows_s]
    q99_sh = [float(r["q999_shift_in_D1_scales"]) for r in rows_s]
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    ya = np.arange(len(ax_names))
    ax.barh(ya - 0.18, med_sh, height=0.34, label="Median shift (D2 - D1) / D1_scale", color=BLUE_MAIN, edgecolor="white", linewidth=0.4, zorder=3)
    ax.barh(ya + 0.18, q99_sh, height=0.34, label="p99.9 shift (D2 - D1) / D1_scale", color=RED_MAIN, edgecolor="white", linewidth=0.4, zorder=3)
    ax.axvline(0, color=SLATE_DARK, linewidth=0.85, zorder=4)
    ax.set_yticks(ya)
    ax.set_yticklabels(ax_names, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Shift in D1 Calibration Scale Units", fontsize=8.4)
    ax.grid(axis="x", linestyle="--", alpha=0.32, color=SLATE_MID, zorder=0)
    ax.legend(frameon=False, loc="lower right", fontsize=7.4)
    fig.tight_layout(pad=0.25)
    fig.savefig(out_dir / "fig5_arch_shift_axes.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig5_arch_shift_axes.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Hyperparameter sensitivity audit
    s_rows = list(csv.DictReader((v5_dir / "table_sensitivity_v5.csv").open(encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(5.6, 2.35), sharey=True)
    sweeps = [
        ("horizon_W", ["10s (1w)", "30s (3w)", "60s (6w)", "120s (12w)"], ["10s", "30s", "60s", "120s"], "(a) Horizon W"),
        ("js_bins", ["B=8", "B=16", "B=32"], ["8", "16", "32"], "(b) JS Bins"),
        ("weight_scale", ["x0.50", "x0.75", "x1.00", "x1.25", "x1.50"], ["0.5x", "0.75x", "1x", "1.25x", "1.5x"], "(c) Weights"),
    ]
    series_cfg = [
        ("D1_multiday_p1", "D1 Multi-Day", BLUE_DARK, "o", "-"),
        ("D2_day23_recal", "D2 Recal", BLUE_MAIN, "s", "-"),
        ("D2_day23_zs", "D2 ZS", RED_MAIN, "^", "--"),
    ]
    for ax_s, (sw, keys, xlabs, ttl) in zip(axes, sweeps):
        xi = np.arange(len(keys))
        for reg, rlab, col, mk, ls in series_cfg:
            ap_vals = [float(next(r["AUPRC"] for r in s_rows if r["sweep"] == sw and r["param"] == k and r["regime"] == reg)) for k in keys]
            t10_vals = [float(next(r["TPR@10FP/h"] for r in s_rows if r["sweep"] == sw and r["param"] == k and r["regime"] == reg)) for k in keys]
            ax_s.plot(xi, ap_vals, color=col, marker=mk, linestyle=ls, linewidth=1.35, markersize=4.0, label=f"{rlab} AP")
            ax_s.plot(xi, t10_vals, color=col, marker=mk, linestyle=":", linewidth=1.15, markersize=3.4, alpha=0.80)
        ax_s.set_xticks(xi)
        ax_s.set_xticklabels(xlabs, fontsize=6.6, rotation=20 if len(xlabs) >= 5 else 0)
        ax_s.set_title(ttl, fontsize=8.0, fontweight="bold")
        ax_s.set_ylim(0.45, 1.00)
        ax_s.grid(axis="y", linestyle="--", alpha=0.30, color=SLATE_MID)
    axes[0].set_ylabel("AUPRC (solid) / TPR@10 (dotted)", fontsize=7.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [l.replace(" AP", "") for l in labels], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.52, 1.05), fontsize=7.2)
    fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=0.6)
    fig.savefig(out_dir / "fig6_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig6_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v5", default=str(V5_DEFAULT))
    ap.add_argument("--v2", default=str(V2_DEFAULT))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_fig0_framework(out_dir)
    render_experiment_figures(Path(args.v5), Path(args.v2), out_dir)
    print(f"[OK] Rendered all 7 paper figures (PDF + PNG) into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
