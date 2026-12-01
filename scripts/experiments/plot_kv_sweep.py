"""Figures and summary tables from a fasterwam_kv_sweep.py output directory.

Usage: python scripts/experiments/plot_kv_sweep.py RESULTS_DIR [RESULTS_DIR ...]
Every figure is drawn only from rows that exist; missing experiments are skipped.
Error bars are 95% bootstrap intervals that resample whole observations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wam_interp.experiments.fasterwam_kv import cluster_bootstrap_ci  # noqa: E402

# Reference palette, first three categorical slots (validated all-pairs, light mode).
COLORS = {"k": "#2a78d6", "v": "#eb6834", "kv": "#1baf7a"}
LABELS = {"k": "K only", "v": "V only", "kv": "K + V"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
REGION_COLORS = {"all": "#2a78d6", "first_frame": "#eb6834", "future": "#1baf7a"}
REGION_LABELS = {"all": "all tokens", "first_frame": "first-frame tokens", "future": "future-frame tokens"}

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titlecolor": INK,
    "legend.frameon": False, "lines.linewidth": 2,
})


def load(dirs):
    rows, cache, closed = [], [], []
    for d in dirs:
        d = Path(d)
        rows += [json.loads(line) for line in (d / "rows.jsonl").read_text().splitlines() if line.strip()]
        if (d / "cache_diff.jsonl").exists():
            cache += [json.loads(line) for line in (d / "cache_diff.jsonl").read_text().splitlines() if line.strip()]
        if (d / "closed_loop" / "closed_loop_summary.json").exists():
            closed += json.loads((d / "closed_loop" / "closed_loop_summary.json").read_text())
    return rows, cache, closed


def stat(members, metric):
    vals = [m[metric] for m in members if m.get(metric) is not None and np.isfinite(m[metric])]
    if not vals:
        return np.nan, np.nan, np.nan, 0
    lo, hi = cluster_bootstrap_ci(vals, [m["obs_id"] for m in members if m.get(metric) is not None
                                         and np.isfinite(m[metric])])
    return float(np.mean(vals)), lo, hi, len(vals)


def add_relative(rows, metric="mean_step_l2"):
    """Add <metric>_rel: deviation divided by the same unit's new-action-noise reference."""
    ref = {r["unit_id"]: r[metric] for r in rows if r["condition"] == "action_seed_resample"}
    for r in rows:
        base = ref.get(r["unit_id"])
        r[f"{metric}_rel"] = r[metric] / base if base else float("nan")
    return rows


def select(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def layer_order(rows):
    layers = sorted({r["layer"] for r in rows if isinstance(r["layer"], int)})
    return layers + (["all"] if any(r["layer"] == "all" for r in rows) else [])


def yerr(mean, lo, hi):
    return [[max(mean - lo, 0) if np.isfinite(lo) else 0], [max(hi - mean, 0) if np.isfinite(hi) else 0]]


def reference_lines(ax, rows, metric, perturbation="none"):
    refs = (("action_seed_resample", "new action noise, same future", (0, (4, 3)), 1.0, "right"),
            ("donor_native", "new action + video noise", (0, (1, 2)), 0.0, "left"),
            ("nudge_a0.01", "numerical floor (1% nudge)", (0, (6, 2, 1, 2)), 0.0, "left"))
    for cond, label, style, x, ha in refs:
        members = [r for r in select(rows, condition=cond, perturbation=perturbation)
                   if r["experiment"] in ("control", "reference")]
        if members:
            m = stat(members, metric)[0]
            ax.axhline(m, color=MUTED, lw=1.2, ls=style, zorder=1)
            ax.annotate(f"{label} ({m:.3g})", (x, m), xycoords=("axes fraction", "data"),
                        xytext=(-4 if ha == "right" else 4, 3), textcoords="offset points", ha=ha, va="bottom",
                        fontsize=8, color=INK2)


def fig_layer_sweep(rows, out, metric="mean_step_l2", ylabel="Mean per-step L2 deviation\n(normalized actions)"):
    sweep = select(rows, experiment="layer_sweep", perturbation="none")
    if not sweep:
        return None
    layers = layer_order(sweep)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.24
    comps = [c for c in ("k", "v", "kv") if select(sweep, component=c)]
    for j, comp in enumerate(comps):
        for i, layer in enumerate(layers):
            mean, lo, hi, n = stat(select(sweep, layer=layer, component=comp), metric)
            if n:
                ax.errorbar(i + (j - (len(comps) - 1) / 2) * width, mean, yerr=yerr(mean, lo, hi), fmt="o",
                            ms=6, color=COLORS[comp], ecolor=COLORS[comp], elinewidth=1.5, capsize=0,
                            mec="#fcfcfb", mew=1.5, zorder=3, label=LABELS[comp] if i == 0 else None)
    if metric.endswith("_rel"):
        ax.axhline(1.0, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.annotate("= change from drawing new action noise", (1.0, 1.0), xycoords=("axes fraction", "data"),
                    xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK2)
    else:
        reference_lines(ax, rows, metric)
    ax.set_xticks(range(len(layers)), [f"L{l}" if l != "all" else "all 8" for l in layers])
    ax.set_xlabel("Condition layer whose future K/V is swapped (donor = same observation, other video seed)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    if metric.endswith("_rel"):
        ax.set_ylim(top=max(ax.get_ylim()[1], 1.15))
    ax.set_title("Experiment A: action change from swapping one layer's future K/V")
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    path = out / f"A_layer_sweep_{metric}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_alpha_sweep(rows, out, metric="mean_step_l2"):
    sweep = [r for r in select(rows, experiment="alpha_sweep", perturbation="none")
             if (r.get("interp") or "linear") == "linear"]
    if not sweep:
        return None
    layers = layer_order(sweep)
    cols = 3
    nrows = int(np.ceil(len(layers) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(10, 2.6 * nrows), sharex=True, squeeze=False)
    for ax, layer in zip(axes.flat, layers):
        for comp in ("k", "v", "kv"):
            members = select(sweep, layer=layer, component=comp)
            alphas = sorted({m["alpha"] for m in members})
            if not alphas:
                continue
            stats = [stat(select(members, alpha=a), metric) for a in alphas]
            means = np.array([s[0] for s in stats])
            ax.fill_between(alphas, [s[1] for s in stats], [s[2] for s in stats], color=COLORS[comp], alpha=0.15, lw=0)
            ax.plot(alphas, means, "-o", color=COLORS[comp], ms=4, mec="#fcfcfb", mew=1, label=LABELS[comp])
            ax.plot([0, 1], [0, means[-1]], color=COLORS[comp], lw=0.8, ls=(0, (2, 2)), alpha=0.7)
        ax.set_title(f"layer {layer}" if layer != "all" else "all 8 condition layers", fontsize=10)
        ax.set_ylim(bottom=0)
    for ax in axes.flat[len(layers):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("alpha (0 = recipient, 1 = donor)")
    for ax in axes[:, 0]:
        ax.set_ylabel("per-step L2 dev.")
    axes.flat[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Experiment B: action change vs interpolation strength (dotted = straight line to alpha=1)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    path = out / f"B_alpha_sweep_{metric}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_alpha_shape(summary, out):
    shapes = [x for x in ((summary or {}).get("alpha_response_shapes") or []) if x.get("interp", "linear") == "linear"]
    if not shapes:
        return None
    layers = []
    for s in shapes:
        if s["layer"] not in layers:
            layers.append(s["layer"])
    layers = sorted([l for l in layers if l != "all"], key=int) + (["all"] if "all" in layers else [])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    width = 0.24
    for j, comp in enumerate(("k", "v", "kv")):
        for i, layer in enumerate(layers):
            vals = [s["midpoint_ratio"] for s in shapes if s["layer"] == layer and s["component"] == comp
                    and np.isfinite(s["midpoint_ratio"])]
            if vals:
                x = i + (j - 1) * width
                ax.scatter(np.full(len(vals), x) + np.random.default_rng(0).uniform(-0.05, 0.05, len(vals)), vals,
                           s=10, color=COLORS[comp], alpha=0.35, lw=0)
                ax.plot([x - 0.09, x + 0.09], [np.median(vals)] * 2, color=COLORS[comp], lw=2.5,
                        label=LABELS[comp] if i == 0 else None)
    ax.axhline(0.5, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.annotate("linear response = 0.5", (1.0, 0.5), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                textcoords="offset points", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(layers)), [f"L{l}" if l != "all" else "all 8" for l in layers])
    ax.set_ylabel("dev(alpha=0.5) / dev(alpha=1)")
    ax.set_title("Experiment B: curve shape (<0.5 late/threshold-like, >0.5 saturating); bar = median")
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    path = out / "B_alpha_midpoint_ratio.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_components(rows, out):
    sweep = select(rows, experiment="layer_sweep", perturbation="none", layer="all")
    if not sweep:
        return None
    metrics = [("first_step_l2", "first action"), ("prefix_mean_step_l2", "executed prefix (mean/step)"),
               ("mean_step_l2", "full chunk (mean/step)")]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    width = 0.24
    for j, comp in enumerate(("k", "v", "kv")):
        for i, (metric, _) in enumerate(metrics):
            mean, lo, hi, n = stat(select(sweep, component=comp), metric)
            if n:
                ax.bar(i + (j - 1) * width, mean, width * 0.92, color=COLORS[comp], label=LABELS[comp] if i == 0 else None,
                       zorder=2)
                ax.errorbar(i + (j - 1) * width, mean, yerr=yerr(mean, lo, hi), fmt="none", ecolor=INK2, elinewidth=1.2,
                            zorder=3)
    ax.set_xticks(range(len(metrics)), [m[1] for m in metrics])
    ax.set_ylabel("L2 deviation (normalized actions)")
    ax.set_title("K only vs V only vs K + V, all 8 condition layers swapped")
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout()
    path = out / "A_components_all_layers.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_per_dim(rows, out):
    sweep = select(rows, experiment="layer_sweep", perturbation="none", layer="all", component="kv")
    ref = select(rows, condition="action_seed_resample", perturbation="none")
    if not sweep:
        return None
    names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.36
    for j, (members, label, color) in enumerate(((sweep, "swap all-layer future K+V", COLORS["kv"]),
                                                 (ref, "new action noise (reference)", MUTED))):
        for d in range(7):
            mean, lo, hi, n = stat(members, f"dim{d}_rms")
            if n:
                ax.bar(d + (j - 0.5) * width, mean, width * 0.92, color=color, label=label if d == 0 else None, zorder=2)
                ax.errorbar(d + (j - 0.5) * width, mean, yerr=yerr(mean, lo, hi), fmt="none", ecolor=INK2,
                            elinewidth=1.2, zorder=3)
    ax.set_xticks(range(7), names)
    ax.set_ylabel("RMS deviation per action dim\n(normalized)")
    ax.set_title("Which action dimensions move")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = out / "A_per_dimension.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_cache_diff(cache, out):
    if not cache:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, kind, title in ((axes[0], "video_seed", "donor = other video seed, same observation"),
                            (axes[1], "other_observation", "donor = other observation, same seed")):
        members = [c for c in cache if c["donor_kind"] == kind and c.get("perturbation", "none") == "none"]
        if not members:
            ax.set_visible(False)
            continue
        layers = sorted({c["layer"] for c in members})
        for j, (region, style) in enumerate((("first_frame", "s"), ("future", "o"))):
            for comp, ls in (("k", "-"), ("v", (0, (3, 2)))):
                ys = [np.mean([c[f"rel_l2_{region}"] for c in members if c["layer"] == l and c["component"] == comp])
                      for l in layers]
                ax.plot(range(len(layers)), ys, marker=style, ls=ls, color=REGION_COLORS[region], ms=5,
                        label=f"{comp.upper()}, {REGION_LABELS[region]}")
        ax.set_xticks(range(len(layers)), [f"L{l}" for l in layers])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("condition layer")
    axes[0].set_ylabel("||donor - recipient|| / ||recipient||")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("How different the donor cache is (characterizes the intervention size)", color=INK, fontsize=11)
    fig.tight_layout()
    path = out / "A_cache_difference.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_cross_observation(rows, out, metric="mean_step_l2"):
    xobs = select(rows, experiment="cross_observation", perturbation="none")
    if not xobs:
        return None
    layers = layer_order(xobs)
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    width = 0.24
    for j, region in enumerate(("all", "first_frame", "future")):
        for i, layer in enumerate(layers):
            mean, lo, hi, n = stat(select(xobs, layer=layer, token_region=region), metric)
            if n:
                ax.errorbar(i + (j - 1) * width, mean, yerr=yerr(mean, lo, hi), fmt="o", ms=6, color=REGION_COLORS[region],
                            elinewidth=1.5, mec="#fcfcfb", mew=1.5, zorder=3,
                            label=REGION_LABELS[region] if i == 0 else None)
    reference_lines(ax, rows, metric)
    ax.set_xticks(range(len(layers)), [f"L{l}" if l != "all" else "all 8" for l in layers])
    ax.set_xlabel("Condition layer (K + V) taken from a different scene's cache, same noise seed")
    ax.set_ylabel("Mean per-step L2 deviation (log scale)")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-3)
    ax.set_title("Cross-scene donor, split by token region")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    path = out / "A_cross_observation_regions.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def layer_tick(layer):
    return f"L{layer}" if layer != "all" else "all 8"


def fig_interp_modes(rows, out, metric="mean_step_l2"):
    sweep = select(rows, experiment="alpha_sweep", perturbation="none")
    norm_rows = [r for r in sweep if r.get("interp") == "norm"]
    if not norm_rows:
        return None
    layers = [l for l in layer_order(sweep) if select(norm_rows, layer=l)]
    fig, axes = plt.subplots(1, len(layers), figsize=(3.2 * len(layers), 3.3), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        for comp in ("v", "kv"):
            for mode, ls in (("linear", "-"), ("norm", (0, (3, 2)))):
                members = [r for r in select(sweep, layer=layer, component=comp) if (r.get("interp") or "linear") == mode]
                alphas = sorted({m["alpha"] for m in members})
                if alphas:
                    ax.plot(alphas, [stat(select(members, alpha=a), metric)[0] for a in alphas], ls=ls, marker="o",
                            ms=3, color=COLORS[comp], label=f"{LABELS[comp]}, {mode}")
        ax.set_title(layer_tick(layer), fontsize=10)
        ax.set_xlabel("alpha")
        ax.set_ylim(bottom=0)
    axes[0][0].set_ylabel("per-step L2 dev.")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Linear vs norm-preserving interpolation (solid vs dashed)", color=INK, fontsize=11)
    fig.tight_layout()
    path = out / "B_linear_vs_norm_interp.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_instruction_swap(rows, out):
    swap = select(rows, experiment="instruction_swap", perturbation="none")
    layered = [r for r in swap if r.get("layer") is not None]
    if not layered:
        return None
    layers = layer_order(layered)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    width = 0.24
    for j, region in enumerate(("future", "first_frame", "all")):
        for i, layer in enumerate(layers):
            mean, lo, hi, n = stat(select(layered, layer=layer, token_region=region), "prefix_steer")
            if n:
                ax.errorbar(i + (j - 1) * width, mean, yerr=yerr(mean, lo, hi), fmt="o", ms=6,
                            color=REGION_COLORS[region], elinewidth=1.5, mec="#fcfcfb", mew=1.5, zorder=3,
                            label=REGION_LABELS[region] if i == 0 else None)
    text = [r for r in swap if r["condition"].endswith("/text_only")]
    if text:
        m = stat(text, "prefix_steer")[0]
        ax.axhline(m, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        ax.annotate(f"donor text to action head only, cache unchanged ({m:.2f})", (0.0, m),
                    xycoords=("axes fraction", "data"), xytext=(4, 3), textcoords="offset points", fontsize=8,
                    color=INK2)
    ax.axhline(1.0, color=INK2, lw=0.8)
    ax.axhline(0.0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(layers)), [layer_tick(l) for l in layers])
    ax.set_xlabel("Condition layers whose K + V come from the other-instruction run (same scene, same noise)")
    ax.set_ylabel("Steering toward the other instruction's action\n(executed prefix; 1 = fully redirected)")
    ax.set_title("Bryce-style instruction swap on Faster-WAM")
    ax.legend(loc="upper left", fontsize=8, title="tokens swapped", title_fontsize=8)
    ax = axes[1]
    suites = sorted({r["suite"] for r in layered})
    for i, suite in enumerate(suites):
        for j, region in enumerate(("future", "first_frame", "all")):
            mean, lo, hi, n = stat(select(layered, suite=suite, layer="all", token_region=region), "prefix_steer")
            if n:
                ax.bar(i + (j - 1) * width, mean, width * 0.92, color=REGION_COLORS[region], zorder=2)
                ax.errorbar(i + (j - 1) * width, mean, yerr=yerr(mean, lo, hi), fmt="none", ecolor=INK2,
                            elinewidth=1.2, zorder=3)
    ax.set_xticks(range(len(suites)), [s.replace("libero_", "") for s in suites])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("All 8 layers, by suite", fontsize=10)
    fig.tight_layout()
    path = out / "S2_instruction_swap_steering.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


NECESSITY_LABELS = {
    "knockout/Lall/future": "hide future\n(196 tokens)", "knockout/Lall/frame1": "hide future\nframe 1 (98)",
    "knockout/Lall/frame2": "hide future\nframe 2 (98)", "knockout/Lall/first_frame": "hide current\nframe (98)",
    "meanablate/Lall/future": "token-mean\nfuture", "meanablate/Lall/first_frame": "token-mean\ncurrent"}


def fig_necessity(rows, out, metric="mean_step_l2_rel"):
    nec = select(rows, experiment="necessity", perturbation="none")
    if not nec:
        return None
    order = [c for c in NECESSITY_LABELS if select(nec, condition=c)]
    order += sorted({r["condition"] for r in nec} - set(order))
    fig, ax = plt.subplots(figsize=(11, 4.3))
    for i, cond in enumerate(order):
        mean, lo, hi, n = stat(select(nec, condition=cond), metric)
        if n:
            color = REGION_COLORS["first_frame"] if cond.endswith("first_frame") else REGION_COLORS["future"]
            ax.bar(i, mean, 0.7, color=color, zorder=2)
            ax.errorbar(i, mean, yerr=yerr(mean, lo, hi), fmt="none", ecolor=INK2, elinewidth=1.2, zorder=3)
    ax.axhline(1.0, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.annotate("= change from new action noise", (1.0, 1.0), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                textcoords="offset points", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(order)), [NECESSITY_LABELS.get(c, c.replace("knockout/", "hide\n").replace("/", " "))
                                      for c in order], fontsize=8)
    ax.set_ylabel("Action change / new-action-noise change")
    ax.set_yscale("log")
    ax.set_title("Necessity: hiding or averaging video tokens for the action head (orange = current frame, green = future)",
                 fontsize=10)
    fig.tight_layout()
    path = out / "S2_necessity.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_shift_patch(rows, out):
    patch = [r for r in rows if r["experiment"] == "shift_patch"]
    if not patch:
        return None
    kinds = sorted({(r["perturbation"], r["severity"]) for r in patch})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    width = 0.26
    panels = ((axes[0], "denoise", "Shifted image + clean K/V: fraction of the shift effect removed"),
              (axes[1], "noise", "Clean image + shifted K/V: fraction of the shift effect induced"))
    for ax, direction, title in panels:
        for j, region in enumerate(("all", "first_frame", "future")):
            for i, (kind, sev) in enumerate(kinds):
                members = select(patch, condition=f"{direction}/Lall/{region}", perturbation=kind, severity=sev)
                mean, lo, hi, n = stat(members, "prefix_steer")
                if n:
                    ax.bar(i + (j - 1) * width, mean, width * 0.92, color=REGION_COLORS[region], zorder=2,
                           label=REGION_LABELS[region] if i == 0 else None)
                    ax.errorbar(i + (j - 1) * width, mean, yerr=yerr(mean, lo, hi), fmt="none", ecolor=INK2,
                                elinewidth=1.0, zorder=3)
        ax.axhline(1.0, color=INK2, lw=0.8)
        ax.axhline(0.0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(kinds)), [f"{k.replace('color_temperature', 'color temp')} {v}" for k, v in kinds],
                      rotation=30, ha="right")
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylabel("Projection onto the shift effect\n(executed prefix; all tokens = 1 by construction)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, title="tokens patched", title_fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = out / "S2_shift_patching.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def ood_baseline_shift(dirs):
    """Distance between each perturbed baseline and the ID baseline of the same observation and seed."""
    shift = []
    for d in dirs:
        act = Path(d) / "actions"
        if not act.exists():
            continue
        files = {p.stem: p for p in act.glob("*.npz")}
        for stem, path in files.items():
            obs, cond, seed = stem.split("__")
            if cond == "none0":
                continue
            ref = files.get(f"{obs}__none0__{seed}")
            if ref is None:
                continue
            with np.load(path) as a, np.load(ref) as b:
                key = "control__no_intervention"
                if key in a and key in b:
                    shift.append({"obs_id": obs, "condition": cond, "seed": seed,
                                  "mean_step_l2": float(np.linalg.norm(a[key] - b[key], axis=1).mean())})
    return shift


def fig_ood(rows, out, dirs):
    ood = [r for r in rows if r["experiment"] == "layer_sweep" and r.get("perturbation") not in (None,)
           and "/patch-" not in r["unit_id"]]
    kinds = sorted({(r["perturbation"], r["severity"]) for r in ood}, key=lambda x: (x[0] != "none", x))
    if len(kinds) < 2:
        return None
    shift = ood_baseline_shift(dirs)
    labels = ["ID" if k == "none" else f"{k.replace('color_temperature', 'color temp')} {s}" for k, s in kinds]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    series = [("all", "kv", "all-layer K+V swap", COLORS["kv"]), ("all", "k", "all-layer K swap", COLORS["k"]),
              ("all", "v", "all-layer V swap", COLORS["v"])]
    width = 0.24
    for j, (layer, comp, label, color) in enumerate(series):
        for i, (kind, sev) in enumerate(kinds):
            mean, lo, hi, n = stat(select(ood, layer=layer, component=comp, perturbation=kind, severity=sev), "mean_step_l2")
            if n:
                ax.errorbar(i + (j - 1) * width, mean, yerr=yerr(mean, lo, hi), fmt="o", ms=6, color=color,
                            elinewidth=1.5, mec="#fcfcfb", mew=1.5, label=label if i == 0 else None, zorder=3)
    for i, (kind, sev) in enumerate(kinds):
        mean = stat(select(rows, condition="action_seed_resample", perturbation=kind, severity=sev), "mean_step_l2")[0]
        ax.plot([i - 0.4, i + 0.4], [mean, mean], color=MUTED, lw=1.2, ls=(0, (4, 3)),
                label="new action noise (reference)" if i == 0 else None)
    ax.set_xticks(range(len(kinds)), labels, rotation=30, ha="right")
    ax.set_ylabel("Mean per-step L2 deviation\nvs that condition's own baseline")
    ax.set_ylim(bottom=0)
    ax.set_title("Experiment C: future-K/V sensitivity under photometric shifts (paired seeds)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax = axes[1]
    if shift:
        for i, (kind, sev) in enumerate(kinds[1:]):
            cond = f"{kind}{sev}"
            vals = [s for s in shift if s["condition"] == cond]
            mean, lo, hi, n = stat(vals, "mean_step_l2")
            if n:
                ax.errorbar(i, mean, yerr=yerr(mean, lo, hi), fmt="o", color=INK2, ms=6, elinewidth=1.5)
        ax.set_xticks(range(len(kinds) - 1), labels[1:], rotation=30, ha="right")
        ax.set_ylim(bottom=0)
        ax.set_ylabel("L2 distance of perturbed vs ID baseline")
        ax.set_title("How much the shift itself moves actions", fontsize=10)
    else:
        ax.set_visible(False)
    fig.tight_layout()
    path = out / "C_ood_sensitivity.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def closed_loop_label(row):
    """Plain-language label and color role for one closed-loop condition."""
    cond = row["condition"]
    body, _, override = cond.partition("|")
    told = f'told "{row["recipient_prompt"]}"' if row.get("recipient_prompt") else "correct instruction"
    if body == "none":
        return told, "control"
    kind, _, rest = body.partition(":")
    if kind == "knockout":
        return {"future": "hide all future tokens (196)", "first_frame": "hide current-frame tokens (98)",
                "frame1": "hide future frame 1 (98)", "frame2": "hide future frame 2 (98)"}.get(rest, cond), \
            ("current" if rest == "first_frame" else "future")
    if kind == "meanablate":
        return f"replace {rest.replace('first_frame', 'current-frame')} tokens by their mean", \
            ("current" if rest == "first_frame" else "future")
    target, _, donor = rest.partition("@")
    region = target.split("/")[-1]
    what = {"future": "future-token", "first_frame": "current-frame", "all": "all-token"}[region]
    src = "true instruction" if donor.startswith("task") else donor
    return f"{told} + {what} K/V from {src}", {"future": "future", "first_frame": "current", "all": "all"}[region]


def fig_closed_loop(closed, out):
    if not closed:
        return None
    role_color = {"control": COLORS["k"], "future": COLORS["kv"], "current": COLORS["v"], "all": MUTED}
    groups = []
    for row in closed:
        key = (row["suite"], row["task_id"], row.get("env_instruction", ""))
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(row)
    n = len(closed) + len(groups)
    fig, ax = plt.subplots(figsize=(10, 0.36 * n + 1.2))
    y, ticks, labels = 0, [], []
    for (suite, task, env), members in groups:
        ax.text(-0.01, y, f"{suite.replace('libero_', 'LIBERO-')} task {task}: \"{env}\"", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.5, fontweight="bold", color=INK)
        y += 1
        for row in members:
            label, role = closed_loop_label(row)
            lo, hi = wilson(row["successes"], row["trials"])
            ax.barh(y, row["success_rate"], 0.7, color=role_color[role], zorder=2)
            ax.errorbar(row["success_rate"], y, xerr=[[row["success_rate"] - lo], [hi - row["success_rate"]]], fmt="none",
                        ecolor=INK2, elinewidth=1.0, zorder=3)
            ax.text(1.06, y, f"{row['successes']}/{row['trials']}", va="center", fontsize=8, color=INK2)
            ticks.append(y)
            labels.append(label)
            y += 1
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Success rate (95% Wilson CI)")
    ax.grid(axis="y", visible=False)
    fig.suptitle("Closed-loop LIBERO, intervention applied at every replan\n"
                 "blue = no intervention · green = future tokens · orange = current frame · gray = all tokens",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    path = out / "closed_loop_success.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def tables(rows, summary, out):
    """Compact markdown tables of the numbers behind the figures."""
    lines = []
    for title, members, keys in (
            ("Controls and references (mean per-step L2, normalized actions)",
             [r for r in rows if r["experiment"] in ("control", "reference")], ("condition", "perturbation", "severity")),
            ("Layer sweep (A)", select(rows, experiment="layer_sweep"), ("layer", "component", "perturbation", "severity")),
            ("Cross-observation donor", select(rows, experiment="cross_observation"), ("layer", "token_region")),
            ("Instruction swap (steer = projection toward the other instruction's action)",
             select(rows, experiment="instruction_swap"), ("suite", "kind", "layer", "token_region")),
            ("Necessity", select(rows, experiment="necessity"), ("condition",)),
            ("Shift patching (steer = fraction of shift effect moved)", select(rows, experiment="shift_patch"),
             ("condition", "perturbation", "severity"))):
        if not members:
            continue
        groups: dict[tuple, list] = {}
        for r in members:
            if r["experiment"] == "instruction_swap":
                r["kind"] = r["condition"].split("/", 1)[1].split("/")[0]
            groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
        lines += [f"### {title}", "", "| " + " | ".join(keys) + " | n | mean L2 | 95% CI | rel. to action noise | "
                  "first-step L2 | gripper flip | prefix steer |", "|" + "---|" * (len(keys) + 7)]
        for key, group in groups.items():
            mean, lo, hi, n = stat(group, "mean_step_l2")
            rel = stat(group, "mean_step_l2_rel")[0]
            first = stat(group, "first_step_l2")[0]
            flip = stat(group, "cmd_prefix_gripper_flip_rate")[0]
            steer = stat(group, "prefix_steer")[0]
            lines.append("| " + " | ".join(str(k) for k in key) + f" | {n} | {mean:.4g} | [{lo:.3g}, {hi:.3g}] | "
                         f"{rel:.3g} | {first:.4g} | {flip:.3g} | {steer:.3g} |")
        lines.append("")
    shapes = (summary or {}).get("alpha_response_shapes", [])
    if shapes:
        lines += ["### Alpha response shape (B)", "", "| layer | component | curves | monotonic | median midpoint ratio | "
                  "median alpha_half |", "|---|---|---|---|---|---|"]
        groups = {}
        for s in shapes:
            groups.setdefault((s["layer"], s["component"]), []).append(s)
        for (layer, comp), group in groups.items():
            mono = np.mean([g["monotonic"] for g in group])
            mid = np.nanmedian([g["midpoint_ratio"] for g in group])
            half = np.nanmedian([g["alpha_half"] for g in group])
            lines.append(f"| {layer} | {comp} | {len(group)} | {mono:.0%} | {mid:.3f} | {half:.3f} |")
    (out / "tables.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    dirs = [Path(d) for d in (argv or sys.argv[1:])]
    if not dirs:
        raise SystemExit(__doc__)
    out = dirs[0] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rows, cache, closed = load(dirs)
    add_relative(rows)
    summary = json.loads((dirs[0] / "summary.json").read_text()) if (dirs[0] / "summary.json").exists() else None
    made = [fig_layer_sweep(rows, out),
            fig_layer_sweep(rows, out, "mean_step_l2_rel", "Deviation / new-action-noise reference\n(1 = as large as resampling)"),
            fig_layer_sweep(rows, out, "first_step_l2", "First-action L2 deviation"),
            fig_layer_sweep(rows, out, "prefix_mean_step_l2", "Executed-prefix L2 deviation\n(first 10 steps)"),
            fig_alpha_sweep(rows, out), fig_alpha_shape(summary, out), fig_components(rows, out),
            fig_per_dim(rows, out), fig_cache_diff(cache, out), fig_cross_observation(rows, out),
            fig_ood(rows, out, dirs), fig_closed_loop(closed, out), fig_interp_modes(rows, out),
            fig_instruction_swap(rows, out), fig_necessity(rows, out), fig_shift_patch(rows, out)]
    tables(rows, summary, out)
    for path in made:
        if path:
            print(path)


if __name__ == "__main__":
    main()
