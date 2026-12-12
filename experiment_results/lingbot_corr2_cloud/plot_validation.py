"""Regenerate the summary from aggregate JSONs, without checkpoints or raw episode files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
NAVY, BLUE, RED, GRID = "#192e44", "#006e8c", "#bd4a20", "#dae0e6"


def interval(ax, item, y, color):
    lo, hi = item["ci"]
    x = item["value"]
    ax.plot([lo, hi], [y, y], color=color, lw=2)
    ax.scatter([x], [y], color=color, s=40, zorder=4)
    ax.text(hi + .13, y, f"{x:+.2f}", color=color, ha="left", va="center", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=.7))


def draw(output, repeats=None):
    goals = json.loads((HERE / "goal_results.json").read_text())
    data = json.loads((repeats or HERE / "trajectory_followup.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": NAVY, "axes.labelcolor": NAVY,
                         "axes.titlecolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY, "font.size": 11})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.3, 5.45))
    fig.subplots_adjust(left=.145, right=.95, top=.76, bottom=.24, wspace=.51)
    fig.text(.04, .91, "LingBot-VA   /   Forecast motion and visible goals", weight="bold", fontsize=19)
    fig.text(.04, .85, "LIBERO-10 and selected LIBERO-Plus variants   •   Within each replanning interval", fontsize=11)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    a.set_title("A    Motion advantage over lookup", loc="left", weight="bold", fontsize=12)
    b.set_title("B    Held-out goal recognition", loc="left", weight="bold", fontsize=12)
    a.axvline(0, color=NAVY, linewidth=1)
    labels = []
    for j, (key, title) in enumerate((("id", "LIBERO-10"), ("ood", "LIBERO-Plus"))):
        suite = data["combined"][key] if repeats else data[key]
        for i, condition in enumerate(("filtered", "all", "excluded") if repeats else ("2", "all", "excluded_at_2")):
            interval(a, suite[condition]["advantage"], 5 - 3*j - i, (BLUE, NAVY, RED)[i])
            labels.append([title + " kept", "All", "Excluded"][i])
    a.set_yticks(range(5, -1, -1), labels)
    a.set_ylim(-.6, 5.6)
    lo, hi = a.get_xlim()
    a.set_xlim(lo - .1, hi + 1.1)
    a.set_xlabel("Lookup error − forecast error (px)", labelpad=10)
    b.axvline(.85, color=RED, linestyle="--", linewidth=1)
    b.text(.85, 3.45, " 85%", color=RED, fontsize=10, ha="left")
    for i, (suite, source) in enumerate((("idb", "real"), ("idb", "rt"), ("ood", "real"), ("ood", "rt"))):
        m = goals[suite]["selected"]["matched_controls"][source]
        lo, hi = m["ba_episode_ci95"]
        y = 3 - i
        b.plot([lo, hi], [y, y], color=BLUE, lw=2)
        b.scatter(m["ba"], y, s=40, color=BLUE)
        b.text(m["ba"], y+.16, f'{m["ba"]:.1%}', ha="center", va="bottom", color=BLUE, fontsize=10)
    b.set_yticks(range(3, -1, -1), ["ID real", "ID round trip", "OOD real", "OOD round trip"])
    b.set_xlim(.32, 1.0)
    b.set_ylim(-.45, 3.7)
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.set_xlabel("Qwen3-VL balanced accuracy", labelpad=10)
    seed = "Three seeds" if repeats else "Seed 42"
    fig.text(.04, .087, f"A   {seed}. The filter retains intervals with at most 2 px tracking error. Bars show 95% start-cluster bootstrap intervals.", fontsize=10)
    fig.text(.04, .041, "B   Seed 42, 10 ID and 41 OOD episodes. Bars show 95% episode bootstrap intervals. Each question also needs a false-positive check.", fontsize=10)
    output.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"validation.{ext}", dpi=180)
    plt.close(fig)


def draw_pilot(output, path):
    data = json.loads(path.read_text())["models"]
    labels = {"lingbot_va": "LingBot-VA", "fastwam_idm": "Fast-WAM IDM", "openwam": "OpenWAM",
              "longwam_idm": "Long-WAM IDM †", "fasterwam": "Faster-WAM †"}
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.45), sharex=True)
    fig.subplots_adjust(left=.17, right=.93, top=.74, bottom=.26, wspace=.4)
    fig.text(.04, .91, "Task 0    /    Does the forecast beat a lookup?", weight="bold", fontsize=19)
    fig.text(.04, .845, "Two starts per suite, three seeds per start. Positive values mean lower gripper error for the forecast.")
    for ax, key, title in zip(axes, ("idb", "ood"), ("LIBERO-10", "Selected LIBERO-Plus"), strict=True):
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=NAVY, lw=1)
        ax.axhline(1.5, color=GRID, ls="--")
        ax.set_ylim(-.5, 4.5)
        ax.set_yticks(range(4, -1, -1), list(labels.values()) if key == "idb" else [])
        for i, name in enumerate(labels):
            row = data[name][key]
            y = 4 - i
            a = row["all"]["advantage"]
            if row["filtered"]:
                b = row["filtered"]["advantage"]
                ax.plot([a, b], [y, y], color=GRID, lw=3)
                ax.scatter(b, y, color=BLUE, s=55, zorder=3)
            ax.scatter(a, y, color=NAVY, marker="|", s=175, zorder=4)
            flag = "" if row["checks_pass"] else " *"
            ax.text(1.035, y, f'{row["successes"]}/{row["episodes"]}{flag}',
                    color=RED if flag else NAVY, transform=ax.get_yaxis_transform(), va="center")
        ax.text(1.035, 1.04, "Solved", transform=ax.transAxes, fontsize=10)
        ax.set_xlabel("Lookup error − forecast error (px)", labelpad=9)
        ax.margins(x=.10)
    fig.text(.04, .115, "┃   All intervals", color=NAVY, weight="bold")
    fig.text(.21, .115, "●   Tracking error ≤ 2 px", color=BLUE, weight="bold")
    fig.text(.46, .115, "†   Estimated video", weight="bold")
    fig.text(.68, .115, "*   Recording check flagged", color=RED, weight="bold")
    fig.text(.04, .047, "Errors measured 4 and 8 steps after replanning, scaled to 128 px. This pilot cannot establish a model ranking.", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"pilot.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=Path)
    p.add_argument("--pilot", type=Path)
    args = p.parse_args()
    draw(args.output, args.repeats)
    if args.pilot:
        draw_pilot(args.output, args.pilot)
