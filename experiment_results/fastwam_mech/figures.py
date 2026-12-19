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
C = {"normal": "#483e8c", "mixed": "#1b76d2", "early": "#dc8969"}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.loads((HERE / "numbers" / f"{name}.json").read_text())


def setup(out):
    """Normal run lifting its first object vs the early run (moving half only) with its fingers closed on nothing."""
    z = np.load(HERE / "figures" / "frames.npz")
    imgs = [(z["normal"][0], f"Normal, step {z['normal_steps'][0]}: lifting its first object"),
            (z["early"][0], f"Early (moving half only), step {z['early_steps'][0]}:\nfingers closed on nothing")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.7), layout="constrained")
    for ax, (img, title) in zip(axes, imgs):
        ax.imshow(img[::-1, ::-1])  # robosuite agentview is upside down
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(title, fontsize=9)
    fig.savefig(out / "setup_empty_grasp.png", dpi=110)
    plt.close(fig)


def bars(ax, rows, n):
    """rows: (label, success [mean, lo, hi], colour)."""
    for x, (_, s, col) in enumerate(rows):
        ax.bar(x, s[0], 0.7, color=col)
        ax.errorbar(x, s[0], yerr=[[s[0] - s[1]], [s[2] - s[0]]], color="0.2", capsize=2, lw=0.8)
        ax.text(x, s[2] + 0.02, f"{round(s[0] * n)}/{n}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])


def result(out):
    m1, pool = load("mech1"), load("mech3_pool")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    s = m1["success"]
    bars(a, [("normal", s["N32"], C["normal"]), ("early gripper,\nnormal arm", s["NaEg"], C["mixed"]),
             ("early arm,\nnormal gripper", s["EaNg"], C["mixed"]), ("early", s["E32"], C["early"])], m1["starts"])
    a.set_title(f"Arm or gripper? (MECH1)\nseed 48, {m1['starts']} starts, replan 32", fontsize=9)
    p = {k: pool[f"s_{k}"]["mean_ci95"] for k in ("N16", "E16", "N32", "E32")}
    bars(b, [("normal\nreplan 16", p["N16"], C["normal"]), ("early, moving\nhalf only\n(replan 16)", p["E16"], C["early"]),
             ("normal\nreplan 32", p["N32"], C["normal"]), ("early, whole\nchunk\n(replan 32)", p["E32"], C["early"])],
         pool["units"])
    b.set_title(f"Which half? (MECH3 + MECH3S)\nseeds 48 and 49 pooled, {pool['units']} seed x start units", fontsize=9)
    for ax in (a, b):
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", ls="--", alpha=0.3)
        ax.set_axisbelow(True)
    a.set_ylabel("Task success (share of starts)")
    fig.tight_layout()
    fig.savefig(out / "success_mech.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "figures")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    setup(out)
    result(out)
