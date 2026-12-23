"""Render the figures from aggregate counts. Requires matplotlib and NumPy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
INK, MUTED, LINE = "#122C40", "#486174", "#D6E0E6"
TEAL, GRAY, ORANGE, PLUM = "#006F6B", "#C7D5E0", "#E99743", "#8F547F"
BLUE = "#2866A1"


def load(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


def title(fig, heading, sub):
    fig.text(0.036, 0.942, heading, color=INK, weight="bold", fontsize=18, va="top")
    fig.text(0.036, 0.878, sub, color=MUTED, fontsize=10.8, va="top")


def save(fig, out):
    fig.savefig(out, dpi=170, facecolor="white", metadata={"Software": "E6 reader aggregate plots"})
    plt.close(fig)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, labelcolor=INK, pad=6)
    ax.grid(axis="x", color=LINE, lw=0.75)
    ax.set_axisbelow(True)


def comparisons(root, out, label):
    table = load(root, "summary")
    n = table["attempts"]
    rows = [
        ("legacy", "Earlier four-image vote"),
        ("v23", "Earlier single image"),
        ("hardq", "Qwen3-VL hardq"),
        ("rgb", "Matched RGB"),
        ("physical", "Physical margins"),
        ("crop", "Object patches"),
        ("both", "Both additions"),
        ("ordering", "Both + ordering"),
        ("history", "Both + ordering + history"),
        ("history_rgb", "RGB + ordering + history"),
        ("combined", "Combined reader"),
    ]
    prior = load(root, "legacy")["all"]
    methods = table["methods"]
    rows = [row for row in rows if row[0] in methods or row[0] == "legacy"]
    s = methods["combined"]["zero"]["successes"]
    fig = plt.figure(figsize=(11.4, 7.35))
    title(
        fig,
        "Which readers got both calls around success right?",
        f"{label}    ·    {s} successes and {n - s} timeouts    ·    Fixed decisions at T−1 and T",
    )
    ax = fig.add_axes([0.26, 0.18, 0.53, 0.565])
    style(ax)
    colors = [TEAL, GRAY, ORANGE, PLUM]
    for j, (key, _) in enumerate(rows):
        data = prior if key == "legacy" else methods[key]["zero"]
        pair = np.asarray(data["pair"])[-2:, -2:]
        exact, late, early, rev = pair[0, 1], pair[0, 0], pair[1, 1], pair[1, 0]
        left = 0.0
        for value, col in zip((exact, late, early, rev), colors, strict=True):
            width = 100 * value / s
            ax.barh(j, width, left=left, height=0.68, color=col)
            left += width
        ax.text(104, j, f"{exact}/{s}", ha="left", va="center", fontsize=10.5, color=INK)
        ax.text(
            123, j, f"{data['terminal'][0][2]}/{n - s}", ha="left", va="center", fontsize=10.5, color=INK
        )
    ax.set_yticks(range(len(rows)), [x[1] for x in rows])
    ax.set_ylim(len(rows) - 0.45, -0.62)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)])
    ax.text(104, -1.05, "Exact", ha="left", va="bottom", fontsize=10, color=MUTED, weight="bold")
    ax.text(
        123,
        -1.05,
        "False yes\nat timeout",
        ha="left",
        va="bottom",
        fontsize=10,
        color=MUTED,
        weight="bold",
    )
    ax.legend(
        handles=[
            Patch(color=color, label=description)
            for color, description in zip(
                colors,
                ("Exact (no, yes)", "Late (no, no)", "Early (yes, yes)", "Reversed (yes, no)"),
                strict=True,
            )
        ],
        loc="lower left",
        bbox_to_anchor=(-0.43, 1.047),
        frameon=False,
        ncol=4,
        fontsize=9.15,
        columnspacing=1.45,
        handlelength=1.12,
        handletextpad=0.46,
        borderaxespad=0,
    )
    fig.text(
        0.036,
        0.065,
        "Bars use successful attempts only. The last column uses the separate timeouts. "
        "History adds the image four commands earlier.",
        color=MUTED,
        fontsize=9.3,
    )
    save(fig, out / "transitions.png")


def diagnostic(root, out, label):
    table = load(root, "summary")
    aux = load(root, "auxiliary")
    loc = load(root, "localization")
    readers = table["methods"]
    fig = plt.figure(figsize=(11.4, 6.3))
    title(
        fig,
        "Finding an object and recognizing task completion",
        f"{label}    ·    Same architecture, with and without physical and spatial training targets",
    )
    ax = fig.add_axes([0.222, 0.48, 0.314, 0.194])
    style(ax)
    names = ("noaux/both", "question_median", "matched/both")
    ticks = ("Without auxiliary losses", "Training median", "With auxiliary losses")
    labels = [PLUM, GRAY, TEAL]
    data = [aux["grid"][n]["object"] for n in names]
    v = [z["absolute_sum"] / z["n"] for z in data]
    ax.barh([0, 1, 2], v, height=0.56, color=labels)
    ax.set_yticks(range(3), ticks)
    ax.set_ylim(2.52, -0.52)
    ax.set_xlim(0, max(v) * 1.28)
    for i, value in enumerate(v):
        ax.text(value + 0.4, i, f"{value:.2f}", va="center", fontsize=10, color=INK)
    fig.text(0.036, 0.736, "A    Projected center error", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.036, 0.372, "B    Exact transitions", fontsize=12.5, color=INK, weight="bold")
    rows = [readers[k]["zero"] for k in ("noaux_both", "both")]
    b = fig.add_axes([0.222, 0.174, 0.314, 0.13])
    style(b)
    b.set_yticks(range(2), [ticks[0], ticks[2]])
    b.set_ylim(1.5, -0.5)
    b.set_xlim(0, 100)
    b.set_xticks(range(0, 101, 25), [f"{p}%" for p in range(0, 101, 25)])
    for j, row in enumerate(rows):
        x, y = row["pair"][1][2], row["successes"]
        b.barh(j, 100 * x / y, height=0.56, color=(PLUM, TEAL)[j])
        b.text(100 * x / y + 1.0, j, f"{x}/{y}", va="center", fontsize=10, color=INK)
    fig.text(0.594, 0.736, "C    Near the first success", fontsize=12.5, color=INK, weight="bold")
    groups = loc["bins"]["matched/both"]
    fig.text(0.594, 0.672, "Mean center error on both adjacent images", fontsize=10, color=MUTED)
    fig.text(0.594, 0.635, "for the requirement that changed", fontsize=10, color=MUTED)
    for i, (name, text) in enumerate(
        zip(
            ("at_most_2", "2_to_4", "above_4", "missing"),
            ("≤ 2 pixels", "> 2 to 4 pixels", "> 4 pixels", "Missing projection"),
            strict=True,
        )
    ):
        a, n = groups[name]
        y = 0.542 - i * 0.076
        fig.text(0.594, y, text, fontsize=10, color=INK)
        fig.text(
            0.946,
            y,
            f"{a}/{n} exact" if n else "No cases",
            ha="right",
            fontsize=10,
            color=INK,
            weight="bold" if i == 0 else "normal",
        )
    fig.text(0.594, 0.211, "Strata use simulator labels after inference.", fontsize=9.4, color=MUTED)
    fig.text(0.594, 0.176, "Task difficulty can differ across them.", fontsize=9.4, color=MUTED)
    fig.text(
        0.036,
        0.052,
        "A uses absolute error per coordinate in a 128 × 128 view at +8. B and C use successful "
        "attempts. The training median uses only the question.",
        fontsize=9.2,
        color=MUTED,
    )
    save(fig, out / "localization.png")


def paired(root, out, label):
    stats = load(root, "paired")["contrasts"]
    show = [
        ("physical-rgb", "Physical margins vs RGB"),
        ("crop-rgb", "Object patches vs RGB"),
        ("both-rgb", "Both additions vs RGB"),
        ("both-noaux_both", "Auxiliary losses vs none"),
        ("ordering-both", "Adding ordering"),
        ("history-ordering", "Adding history"),
        ("history-history_rgb", "Both additions with history"),
        ("large_ordering-ordering", "224 vs 128 pixels, ordering"),
        ("rule_direct-both", "Direct physical decision vs both"),
        ("combined-rgb", "Combined vs RGB"),
    ]
    show = [v for v in show if v[0] in stats]
    fig = plt.figure(figsize=(11.4, 6.65))
    title(
        fig,
        "How much did the exact transition rate change?",
        f"{label}    ·    Paired differences in percentage points and 95% intervals",
    )
    ax = fig.add_axes([0.346, 0.261, 0.445, 0.516])
    style(ax)
    bound = max(abs(v) * 100 for k, _ in show for v in stats[k]["exact"]["ci95"])
    step = 2 if bound < 9 else 5 if bound < 23 else 10
    lim = int(np.ceil((bound + 0.5) / step) * step)
    ax.set_xlim(-lim, lim)
    ax.set_xticks(np.arange(-lim, lim + 1, step))
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_ylim(len(show) - 0.5, -0.5)
    ax.set_yticks(range(len(show)), [v[1] for v in show])
    for i, (k, _) in enumerate(show):
        s = stats[k]["exact"]
        point = 100 * s["change"] / s["support"]
        low, high = np.asarray(s["ci95"]) * 100
        color = TEAL if k == "both-rgb" else BLUE
        ax.plot([low, high], [i, i], color=color, lw=2.1, solid_capstyle="round")
        ax.scatter([point], [i], s=48, c=color, edgecolors="white", linewidths=0.75, zorder=5)
        ax.text(
            lim * 1.09, i, f"{point:+.1f}  [{low:+.1f}, {high:+.1f}]", fontsize=9.7, va="center", color=INK
        )
    other = stats["combined-hardq"]["exact"]
    point = 100 * other["change"] / other["support"]
    low, high = np.asarray(other["ci95"]) * 100
    fig.text(
        0.036,
        0.145,
        f"Combined vs Qwen3-VL hardq     {point:+.1f} points   [{low:+.1f}, {high:+.1f}]",
        fontsize=10.8,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.036,
        0.082,
        "Positive values favor the first reader or the added feature. Resampling keeps all "
        "policies and appearances of a physical start together.",
        fontsize=9.3,
        color=MUTED,
    )
    fig.text(
        0.036,
        0.049,
        "Intervals condition on these tasks and trained weights. The comparisons share data, "
        "and the intervals are pointwise.",
        fontsize=9.3,
        color=MUTED,
    )
    save(fig, out / "paired.png")


def qwen_timing(root, out, label):
    """Five snapshots of the same successes. The seeds share an evaluation batch schedule."""
    systems = load(root, "repeats")["methods"]
    n = systems["base"]["zero"]["successes"]
    timeouts = systems["base"]["zero"]["attempts"] - n
    fig = plt.figure(figsize=(11.6, 6.5))
    title(
        fig,
        "How often did each reader say yes near success?",
        f"{label}   ·   {n} successes   ·   Last five execution images   ·   Same inputs for every Qwen fit",
    )
    ax = fig.add_axes([0.083, 0.275, 0.365, 0.441])
    style(ax)
    ax.grid(False, axis="x")
    ax.grid(axis="y", color=LINE, linewidth=0.75)
    ax.set_ylim(-3, 103)
    ax.set_yticks(range(0, 101, 20), [f"{z}%" for z in range(0, 101, 20)])
    ax.set_xlim(-4.16, 0.16)
    ax.set_xticks(range(-4, 1), ["T−4", "T−3", "T−2", "T−1", "T"])
    ax.set_title("A   Share read as complete", color=INK, loc="left", weight="bold", fontsize=11.5, pad=15)
    x = np.arange(-4, 1)
    series = {k: np.asarray(v["yes"]["success"]) * 100 / n for k, v in systems.items()}
    seed = np.stack([series[f"q{i}"] for i in range(3)])
    ax.fill_between(x, seed.min(0), seed.max(0), color=BLUE, alpha=0.14, lw=0)
    for key, text, c, mark in (
        ("base", "Qwen base", PLUM, "s"),
        ("qmean", "Qwen mean", BLUE, "o"),
        ("rgb", "RGB", MUTED, "D"),
        ("combined", "Combined", TEAL, "^"),
    ):
        ax.plot(x, series[key], marker=mark, markersize=5, label=text, color=c, lw=2)
    ax.legend(
        ncol=2,
        fontsize=9.5,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.135),
        columnspacing=1.3,
        labelcolor=INK,
    )
    bars = fig.add_axes([0.642, 0.211, 0.184, 0.505])
    style(bars)
    rows = [
        ("base", "Qwen base"),
        ("q0", "Fit 0"),
        ("q1", "Fit 1"),
        ("q2", "Fit 2"),
        ("qmean", "Qwen mean"),
        ("rgb", "RGB"),
        ("both", "Physical + crop"),
        ("combined", "Combined"),
    ]
    bars.set_title("B   Exact transitions", loc="left", color=INK, weight="bold", fontsize=11.5, pad=15)
    bars.set_ylim(len(rows) - 0.5, -0.5)
    bars.set_yticks(range(len(rows)), [name for _, name in rows])
    bars.set_xlim(0, 100)
    bars.set_xticks((0, 50, 100), ("0%", "50%", "100%"))
    for i, (key, _) in enumerate(rows):
        row = systems[key]["zero"]
        exact = row["pair"][1][2]
        shade = {"base": PLUM, "qmean": BLUE, "both": MUTED, "rgb": MUTED, "combined": TEAL}.get(
            key, "#90B6D8"
        )
        bars.barh(i, 100 * exact / n, color=shade, height=0.58)
        bars.text(107, i, f"{exact}/{n}", ha="left", va="center", fontsize=9.6, color=INK)
        bars.text(
            145, i, f"{row['terminal'][0][2]}/{timeouts}", ha="left", va="center", fontsize=9.6, color=INK
        )
    bars.text(107, -0.79, "Exact", color=MUTED, fontsize=8.8)
    bars.text(145, -0.79, "Timeout FP", color=MUTED, fontsize=8.8)
    fig.text(
        0.036,
        0.085,
        "The band spans the three individual Qwen fits. Qwen mean averages the margins before deciding. "
        "The base has no fine-tuning.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.text(
        0.036,
        0.047,
        "An exact transition requires no at T−1 and yes at T. The rightmost column counts yes at the last image of each timeout.",
        fontsize=9.5,
        color=MUTED,
    )
    save(fig, out / "qwen.png")


def sampling_clock(root, out, label):
    """Compare conditional rates under three different choices of execution image."""
    x = load(root, "combined")
    scheduled = x["scheduled"]["zero"]["all"]["real"]
    samples = (
        ("All +8 windows", scheduled["complete"]),
        ("Last +8 per attempt", scheduled["last_complete"]),
        ("Final frame at T", x["end"]["zero"]["all"]["terminal"]),
    )
    fig = plt.figure(figsize=(11.4, 5.1))
    title(
        fig,
        "When the reader said yes, was the task complete?",
        f"{label}    ·    Combined reader on real images    ·    Same weights and zero cutoff",
    )
    rows = []
    for _, (negative, positive) in samples:
        tp, fp = positive[2], negative[2]
        rows.append(((sum(positive), sum(positive + negative)), (tp, tp + fp)))
    for col, (name, color) in enumerate(
        (("A    How often was the task complete?", BLUE), ("B    How often was a yes correct?", TEAL))
    ):
        ax = fig.add_axes([0.204 + 0.407 * col, 0.333, 0.232, 0.368])
        style(ax)
        ax.set_title(name, loc="left", color=INK, fontsize=11, weight="bold", pad=12)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_ylim(2.5, -0.5)
        ax.set_yticks(range(3), [label if col == 0 else "" for label, _ in samples])
        for i, row in enumerate(rows):
            num, den = row[col]
            if den == 0:
                ax.text(1.07, i, "No calls", fontsize=10, va="center", color=MUTED)
                continue
            fraction = num / den
            ax.barh(i, fraction, height=0.38, color=color)
            ax.scatter([fraction], [i], s=22, color=color, zorder=4, clip_on=False)
            ax.text(1.075, i - 0.135, f"{fraction:.1%}", weight="bold", color=INK, fontsize=11, va="center")
            ax.text(1.075, i + 0.155, f"{num:,}/{den:,}", color=MUTED, fontsize=9.5, va="center")
    fig.text(
        0.036,
        0.145,
        "A rollout stops on success or timeout. The +8 window lands on success only when the timing matches.",
        color=INK,
        fontsize=10,
    )
    fig.text(
        0.036,
        0.079,
        "The last window and final frame are selected in hindsight. These overlapping samples measure different success rates.",
        color=MUTED,
        fontsize=9.5,
    )
    save(fig, out / "sampling.png")


def cutoff_limits(root, out, label):
    """Each row uses the same scores. Hindsight columns give upper bounds only."""
    split = load(root, "summary")["split"]
    panel = load(root.parent, "cutoff_bounds")["panels"][split]
    n = panel["successes"]
    readers = [
        ("hardq", "Qwen3-VL hardq"),
        ("rgb", "Matched RGB"),
        ("both", "Physical + patches"),
        ("history", "With ordering + history"),
        ("combined", "Combined reader"),
    ]
    columns = [
        ("at_zero", "At zero", BLUE),
        ("ceiling", "Best shared", TEAL),
        ("per_task_ceiling", "Best by task", TEAL),
        ("rising", "Score rose", MUTED),
    ]
    fig = plt.figure(figsize=(11.4, 5.7))
    title(
        fig,
        "Could a better cutoff fix the timing errors?",
        f"{label}    ·    Counts among {n} successes    ·    Same image scores in each column",
    )
    fig.text(0.599, 0.771, "HINDSIGHT UPPER BOUNDS", color=TEAL, fontsize=9, weight="bold", ha="center")
    for i, (key, heading, color) in enumerate(columns):
        x = 0.249 + 0.188 * i
        ax = fig.add_axes([x, 0.260, 0.115, 0.403])
        ax.set_axis_off()
        ax.set_xlim(0, n)
        ax.set_ylim(4.5, -0.5)
        fig.text(x, 0.693, heading, color=INK, weight="bold", fontsize=11)
        for j, (reader, name) in enumerate(readers):
            count = panel["readers"][reader]["adjacent"][key]
            ax.barh(j, n, color="#E6EDF1", height=0.32)
            ax.barh(j, count, color=color, height=0.32)
            ax.text(1.07 * n, j, str(count), color=INK, fontsize=10.5, va="center", weight="bold")
            if not i:
                ax.text(-0.14 * n, j, name, fontsize=10, color=INK, ha="right", va="center")
    fig.text(
        0.036,
        0.158,
        "An exact pair needs a no just before success and a yes at success. A rise alone can leave both scores on the same side.",
        color=INK,
        fontsize=9.6,
    )
    fig.text(
        0.036,
        0.085,
        "The two middle columns use the answers to bound what any fixed cutoff could achieve. They ignore timeout errors.",
        color=MUTED,
        fontsize=9.6,
    )
    save(fig, out / "cutoffs.png")


def fixed_states(root, out):
    """Compare two appearances of the same physics for each source separately."""
    report = load(root.parent, "views")
    rows = []
    for source, label in (("idb", "Ordinary"), ("ood", "Plus")):
        for name, reader in (("combined", "Combined"), ("hardq", "Qwen hardq")):
            values = report["readers"][name][source]["all"]
            a = values["ordinary_pair"][0][1]
            b = values["plus_pair"][0][1]
            n = values["successes"]
            lo, hi = values["interval"]
            rows.append((label, reader, a, b, n, (b - a) * 100 / n, lo * 100, hi * 100))
    fig = plt.figure(figsize=(11.6, 5.5))
    title(
        fig,
        "Does the reader change its answer when only the view changes?",
        "Fresh starts    ·    Exact transitions on the same recorded states rendered in two appearances",
    )
    for x, label in (
        (0.036, "Source run"),
        (0.162, "Reader"),
        (0.305, "Ordinary"),
        (0.411, "Plus"),
        (0.512, "Plus minus ordinary"),
        (0.793, "Points [95% interval]"),
    ):
        fig.text(x, 0.732, label, color=MUTED, fontsize=10.5, weight="bold")
    left, height = 0.30, 0.40
    ax = fig.add_axes([0.512, left, 0.245, height])
    style(ax)
    ax.axvline(0, color=INK, lw=1)
    ax.axhline(1.5, color=LINE, lw=0.8)
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks([])
    extent = max(max(abs(lo), abs(hi)) for *_, lo, hi in rows)
    tick = 5 if extent < 14 else 10 if extent <= 30 else 20
    span = int(np.ceil((extent + 1) / tick)) * tick
    ax.set_xlim(-span, span)
    ax.set_xticks(np.arange(-span, span + 1, tick))
    for i, (source, name, a, b, n, diff, lo, hi) in enumerate(rows):
        y = left + height * (1 - (i + 0.5) / len(rows))
        color = TEAL if name == "Combined" else BLUE
        ax.plot([lo, hi], [i, i], color=color, lw=2.4, solid_capstyle="round")
        ax.scatter([diff], [i], s=54, c=color, edgecolors="white", lw=0.8, zorder=5)
        for x, text in (
            (0.036, source),
            (0.162, name),
            (0.305, f"{a}/{n}"),
            (0.411, f"{b}/{n}"),
            (0.793, f"{diff:+.1f}  [{lo:+.1f}, {hi:+.1f}]"),
        ):
            fig.text(x, y, text, color=INK, fontsize=10.5, va="center")
    metrics = report["by_source"]
    passed = sum(s["qualified"] for s in metrics.values())
    total = report["audit"]["attempts"]
    fig.text(
        0.036,
        0.138,
        f"All successful runs are shown. {passed}/{total} attempts passed both the geometry and native-image checks. "
        "Intervals resample starts within task.",
        color=INK,
        fontsize=9.5,
    )
    fig.text(
        0.036,
        0.074,
        "Post hoc rendering check. The original policy ran only in its source scene. The two counts assess the reader on that same trajectory.",
        color=MUTED,
        fontsize=9.5,
    )
    save(fig, out / "views.png")


def render(root, out):
    out.mkdir(parents=True, exist_ok=True)
    label = {
        "dev": "Development",
        "test": "Previously studied starts",
        "prospective": "Fresh physical starts",
    }[load(root, "summary")["split"]]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": True})
    for chart in (comparisons, diagnostic, paired, sampling_clock, cutoff_limits):
        chart(root, out, label)
    if (root / "repeats.json").is_file():
        qwen_timing(root, out, label)
    if load(root, "summary")["split"] == "prospective":
        fixed_states(root, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "numbers" / "prospective")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    render(args.input, args.out)
