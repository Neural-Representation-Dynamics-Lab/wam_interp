"""Rebuild figures/*.png from numbers/*.json and figures/frames.npz.

  python figures.py [--out DIR]   (Matplotlib 3.10, NumPy)
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
C = {"47": "#483e8c", "48": "#1b76d2", "held": "#dc8969"}
CLIPS = {"normal": [0, 1, 2, 3, 4, 5, 6, 7, 8], "early": [0, 2, 4, 6, 8, 8, 8, 8, 8],
         "late": [0, 0, 0, 0, 0, 2, 4, 6, 8], "slow": [0, 0, 1, 1, 2, 2, 3, 3, 4]}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.loads((HERE / "numbers" / f"{name}.json").read_text())


def setup(out):
    """The four re-timings, shown with simulator frames of one normal first chunk (flipped 180 degrees)."""
    z = np.load(HERE / "figures" / "frames.npz")
    frames = z["normal"][:, ::-1, ::-1]  # [9, H, W, 3]; robosuite agentview is upside down
    fig, axes = plt.subplots(4, 9, figsize=(9, 4.6))
    for r, (clip, idx) in enumerate(CLIPS.items()):
        for c, k in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(frames[k])
            ax.set_xticks([]), ax.set_yticks([])
            held = clip != "normal" and idx[c] == idx[c - 1] if c else False
            for s in ax.spines.values():
                s.set_visible(held)
                s.set_color(C["held"]), s.set_linewidth(2)
            ax.set_title(str(k), fontsize=8, pad=2)
        axes[r, 0].set_ylabel(clip, fontsize=9)
    fig.suptitle("Frame shown at each of the 9 future positions (orange: the frame repeats the one before)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "setup_retiming.png", dpi=110)
    plt.close(fig)


def bars(ax, xs, rows, width):
    """rows: (label offset, success [mean, lo, hi], n, colour)."""
    for x, (off, s, n, col) in zip(xs, rows):
        ax.bar(x + off, s[0], width, color=col)
        ax.errorbar(x + off, s[0], yerr=[[s[0] - s[1]], [s[2] - s[0]]], color="0.2", capsize=2, lw=0.8)
        ax.text(x + off, s[2] + 0.02, f"{round(s[0] * n)}/{n}", ha="center", fontsize=7.5)


def result(out):
    cl1, cl2, cl3, cl3r = load("cl1"), load("cl2"), load("cl3"), load("cl3r")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1, 1.6]})
    n1 = cl1["starts"]
    rows = [(0, cl1["success"][a], n1, C["47"]) for a in ("N32", "E32", "N10", "E10")]
    bars(a, [0, 1, 2.5, 3.5], rows, 0.75)
    a.set_xticks([0, 1, 2.5, 3.5], ["normal\nreplan 32", "early\nreplan 32", "normal\nreplan 10", "early\nreplan 10"])
    a.set_title(f"Rendered successful rollout (CL1)\nseed 47, {n1} starts", fontsize=9)
    clips = ["normal", "early", "late", "slow"]
    s47 = {"normal": cl2["success"]["N32"], "early": cl2["success"]["E32"], "late": cl3["success"]["L32"],
           "slow": cl3["success"]["S32"]}
    s48 = {"normal": cl3r["success"]["N32"], "early": cl3r["success"]["E32"], "late": cl3r["success"]["L32"]}
    w = 0.38
    bars(b, range(4), [(-w / 2, s47[c], cl2["starts"], C["47"]) for c in clips], w)
    bars(b, range(3), [(w / 2, s48[c], cl3r["starts"], C["48"]) for c in clips[:3]], w)
    b.set_xticks(range(4), clips)
    b.set_title(f"Model's own future, re-timed (CL2, CL3, CL3R)\nreplan 32, {cl2['starts']} starts", fontsize=9)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C["47"]), plt.Rectangle((0, 0), 1, 1, color=C["48"])],
             labels=["seed 47", "seed 48"], frameon=False, loc="upper center", ncol=2, fontsize=8)
    for ax in (a, b):
        ax.set_ylim(0, 1.22)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", ls="--", alpha=0.3)
        ax.set_axisbelow(True)
    a.set_ylabel("Task success (share of starts)")
    fig.tight_layout()
    fig.savefig(out / "success_by_timing.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "figures")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    setup(out)
    result(out)
