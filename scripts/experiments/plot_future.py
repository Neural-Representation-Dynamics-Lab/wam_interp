"""Figures and tables for stage-3 imagined-future runs (fasterwam_future_sweep.py) and stage-3 closed loop.

Usage: python scripts/experiments/plot_future.py RESULTS_DIR [RESULTS_DIR ...] [--out DIR]
Each figure is drawn only from data that exist. Error bars: 95% bootstrap over observations
(open loop) or Wilson intervals (closed loop). Deviations are divided by the same unit's
new-action-noise reference ("x action noise").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_kv_sweep import INK2, MUTED, add_relative, plt, select, stat, wilson  # noqa: E402  (style, stats)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
REL = "mean_step_l2_rel"
RELLAB = "Change in action chunk\n(x new-action-noise change)"


def load(dirs):
    rows, closed, calib, arrays, futures, objects = [], [], [], {}, {}, {}
    for d in map(Path, dirs):
        if (d / "rows.jsonl").exists():
            rows += [json.loads(line) for line in (d / "rows.jsonl").read_text().splitlines() if line.strip()]
        for name, sink in (("closed_loop_summary.json", closed), ("closed_loop_calibration.json", calib)):
            path = d / "closed_loop" / name
            if path.exists():
                sink += json.loads(path.read_text())
        if (d / "arrays").is_dir():
            for p in sorted((d / "arrays").glob("*.npz")):
                arrays[p.stem] = p
        if (d / "futures").is_dir():
            for p in sorted((d / "futures").glob("*.npz")):
                futures[p.stem] = p
        if (d / "object_pixels.json").exists():
            objects.update(json.loads((d / "object_pixels.json").read_text()))
    return add_relative(rows) if rows else rows, closed, calib, arrays, futures, objects


def m_ci(members, metric):
    mean, lo, hi, n = stat(members, metric)
    return mean, lo, hi, n


def err(mean, lo, hi):
    return np.array([[max(mean - lo, 0) if np.isfinite(lo) else 0], [max(hi - mean, 0) if np.isfinite(hi) else 0]])


def hbars(ax, labels, stats, colors, xlabel, ref=None, ref_label=None):
    y = np.arange(len(labels))[::-1]
    for yi, (mean, lo, hi, _), color in zip(y, stats, colors):
        ax.barh(yi, mean, color=color, height=0.62)
        ax.errorbar(mean, yi, xerr=err(mean, lo, hi), color=INK2, capsize=2, lw=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    if ref is not None and np.isfinite(ref):
        ax.axvline(ref, color=MUTED, ls=(0, (4, 3)), lw=1.2)
        if ref_label:
            ax.annotate(ref_label, (ref, 1.0), xycoords=("data", "axes fraction"), ha="left", va="bottom",
                        fontsize=8, color=INK2, xytext=(3, 2), textcoords="offset points")


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.png")


def ref_value(rows, condition="action_seed_resample", metric=REL):
    members = [r for r in rows if r["condition"] == condition and r["experiment"] == "reference"]
    return m_ci(members, metric)[0] if members else np.nan


# ---------------------------------------------------------------- future: decode


def unit_arrays(arrays, experiment):
    return {k[:-len(f"__{experiment}")]: v for k, v in arrays.items() if k.endswith(f"__{experiment}")}


def fig_decoded(arrays, futures, out, n_units=3, wanted=None):
    candidates = {k: p for k, p in unit_arrays(arrays, "future").items() if k.endswith("__a0")}
    if wanted:
        picked = [(f"{w}__a0", candidates[f"{w}__a0"]) for w in wanted if f"{w}__a0" in candidates]
    else:
        picked = list(candidates.items())[:n_units]
    if not picked:
        return
    for key, path in picked:
        with np.load(path, allow_pickle=False) as d:
            prompts = [str(p) for p in d["prompts"]]
            if "frames_x0__p0" not in d:
                continue
            obs_id = key.rsplit("__", 1)[0]
            cols = ["now", "one-step\n+16 steps", "one-step\n+32 steps", "10-step video\n+16", "10-step video\n+32",
                    "real\n+16", "real\n+32"]
            fig, axes = plt.subplots(len(prompts), len(cols), figsize=(2.3 * len(cols), 1.45 * len(prompts) + 0.6),
                                     squeeze=False)
            for i, prompt in enumerate(prompts):
                x0, gen = d[f"frames_x0__p{i}"], d[f"frames_gen__p{i}"]
                real = None
                if f"{obs_id}__p{i}" in futures:
                    with np.load(futures[f"{obs_id}__p{i}"], allow_pickle=False) as f:
                        real = f["frames"][[0, 4, 8]]
                images = [x0[0], x0[1], x0[2], gen[1], gen[2], None if real is None else real[1],
                          None if real is None else real[2]]
                for j, image in enumerate(images):
                    ax = axes[i, j]
                    ax.axis("off")
                    if image is not None:
                        ax.imshow(image)
                    if i == 0:
                        ax.set_title(cols[j], fontsize=8)
                axes[i, 0].text(-0.04, 0.5, ("scene's own: " if i == 0 else "other: ") + prompt, fontsize=7,
                                ha="right", va="center", transform=axes[i, 0].transAxes, wrap=True)
            fig.suptitle(f"{obs_id}: imagined future vs what happened (each row: that instruction's own chunk "
                         "executed in the simulator)", fontsize=9, y=1.0)
            fig.subplots_adjust(wspace=0.03, hspace=0.08, left=0.2)
            save(fig, out, f"F1_decoded_{obs_id}")


def alignment_records(arrays):
    """Per (unit, donor): predicted vs real future differences between two instructions, in latent space."""
    units = {}
    for key, path in unit_arrays(arrays, "future").items():
        with np.load(path, allow_pickle=False) as d:
            n = len(d["prompts"])
            if "real__p0" not in d:
                continue
            get = lambda name, i: d[f"{name}__p{i}"].astype(np.float32)[0, :, 1:]  # noqa: E731  [C, F-1, h, w]
            units[key] = {i: {"P": get("x0_s0", i), "S": get("x0_s1", i), "G": get("gen", i),
                              "R": get("real", i)} for i in range(n) if f"real__p{i}" in d}
    records = []

    def cos(a, b):
        a, b = a.ravel(), b.ravel()
        return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))

    keys = sorted(units)
    for key in keys:
        u = units[key]
        if 0 not in u:
            continue
        for i in u:
            if i == 0:
                continue
            rec = {"unit": key, "donor": i, "obs_id": key.rsplit("__", 1)[0]}
            for name in ("P", "G"):
                d_pred, d_real = u[0][name] - u[i][name], u[0]["R"] - u[i]["R"]
                for f in range(d_pred.shape[1]):
                    rec[f"{name}_cos_f{f + 1}"] = cos(d_pred[:, f], d_real[:, f])
                    nulls = [cos(d_pred[:, f], units[o][0]["R"][:, f] - units[o][i]["R"][:, f])
                             for o in keys if o != key and o.rsplit("__", 1)[0] != rec["obs_id"]
                             and 0 in units[o] and i in units[o]]
                    rec[f"{name}_null_f{f + 1}"] = float(np.mean(nulls)) if nulls else np.nan
                e = lambda a, b: float(np.linalg.norm(a - b))  # noqa: E731
                rec[f"{name}_match"] = float(e(u[0][name], u[0]["R"]) + e(u[i][name], u[i]["R"])
                                             < e(u[0][name], u[i]["R"]) + e(u[i][name], u[0]["R"]))
            rec["seed_over_instruction"] = float(np.linalg.norm(u[0]["P"] - u[0]["S"]) /
                                                 max(np.linalg.norm(u[0]["P"] - u[i]["P"]), 1e-12))
            rec["real_gap"] = float(np.linalg.norm(u[0]["R"] - u[i]["R"]))
            records.append(rec)
    return records


def fig_alignment(arrays, out):
    recs = alignment_records(arrays)
    if not recs:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    ax = axes[0]
    groups = [("P", "one-step estimate\n(what the cache pass sees)"), ("G", "10-step generated\nvideo")]
    width = 0.2
    frames = sorted({int(k.split("_f")[1]) for k in recs[0] if "_cos_f" in k})
    for g, (name, label) in enumerate(groups):
        for fi, f in enumerate(frames):
            x = g + (fi - 0.5) * width * 2.2
            for j, (kind, color) in enumerate((("cos", SERIES[0]), ("null", MUTED))):
                mean, lo, hi, _ = m_ci([{"obs_id": r["obs_id"], "v": r[f"{name}_{kind}_f{f}"]} for r in recs], "v")
                xx = x + (j - 0.5) * width
                ax.bar(xx, mean, width=width * 0.95, color=color,
                       label=(["same scene (matched)", "other scenes (null)"][j] if g == 0 and fi == 0 else None))
                ax.errorbar(xx, mean, yerr=err(mean, lo, hi), color=INK2, capsize=2, lw=1)
                if j == 0:
                    ax.annotate(f"+{16 * f}", (xx + width / 2, 0), xytext=(0, -12), textcoords="offset points",
                                ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.tick_params(axis="x", pad=16)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("cosine( predicted A-B difference,\n           real A-B difference )")
    ax.set_title("Does the imagined future change the way the real one does?")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    for g, (name, label) in enumerate(groups):
        mean, lo, hi, _ = m_ci([{"obs_id": r["obs_id"], "v": r[f"{name}_match"]} for r in recs], "v")
        ax.bar(g, mean, color=SERIES[g + 1], width=0.6)
        ax.errorbar(g, mean, yerr=err(mean, lo, hi), color=INK2, capsize=2, lw=1)
    ax.axhline(0.5, color=MUTED, ls=(0, (4, 3)), lw=1.2)
    ax.annotate("chance", (1.3, 0.5), fontsize=8, color=INK2, va="bottom", ha="right")
    ax.set_xticks([0, 1], ["one-step", "10-step"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Pairs matched to the right real future")
    ax.set_title("Matching accuracy")
    ax = axes[2]
    mean, lo, hi, _ = m_ci([{"obs_id": r["obs_id"], "v": r["seed_over_instruction"]} for r in recs], "v")
    ax.bar(0, mean, color=SERIES[3], width=0.5)
    ax.errorbar(0, mean, yerr=err(mean, lo, hi), color=INK2, capsize=2, lw=1)
    ax.axhline(1.0, color=MUTED, ls=(0, (4, 3)), lw=1.2)
    ax.set_xticks([0], ["one-step estimate"])
    ax.set_ylabel("|change from a new video seed|\n/ |change from another instruction|")
    ax.set_title("Seed vs instruction")
    fig.tight_layout()
    save(fig, out, "F2_prediction_alignment")
    return recs


# ---------------------------------------------------------------- future: oracle / depth / averaging / time


def sigma_of(c):
    return float(c.rsplit("/s", 1)[1])


def fig_oracle(rows, out):
    oracle = select(rows, experiment="oracle")
    if not oracle:
        return
    sources = sorted({r["future_source"] for r in oracle})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7))
    groups = {"own instruction's real future": [s for s in sources if s == "real_p0"],
              "another instruction's real future": [s for s in sources if s.startswith("real_p") and s != "real_p0"],
              "still frames (nothing moves)": [s for s in sources if s == "still"]}
    colors = {k: c for k, c in zip(groups, (SERIES[0], SERIES[1], SERIES[3]))}
    for name, members in groups.items():
        if not members:
            continue
        rs = [r for r in oracle if r["future_source"] in members]
        sig = sorted({r["sigma"] for r in rs}, reverse=True)
        for ax, metric in zip(axes, (REL, "steer", "pos_speed")):
            if metric == "steer" and name != "another instruction's real future":
                continue
            stats = [m_ci([r for r in rs if r["sigma"] == s], metric) for s in sig]
            mean = np.array([s[0] for s in stats])
            lo, hi = np.array([s[1] for s in stats]), np.array([s[2] for s in stats])
            ax.plot(sig, mean, marker="o", ms=5, color=colors[name], label=name)
            ax.fill_between(sig, lo, hi, color=colors[name], alpha=0.15, lw=0)
    swaps = [r for r in select(rows, experiment="instruction") if r["condition"].endswith("/Lall/future")]
    if swaps:
        v = m_ci(swaps, "steer")[0]
        axes[1].axhline(v, color=MUTED, ls=(0, (4, 3)), lw=1.2)
        axes[1].annotate("model's own imagined future\nfor that instruction (swap)", (0.98, v), xycoords=("axes fraction",
                         "data"), ha="right", va="bottom", fontsize=8, color=INK2)
    base_speed = m_ci(select(rows, experiment="control", condition="no_intervention"), "pos_speed")[0]
    axes[2].axhline(base_speed, color=MUTED, ls=(0, (4, 3)), lw=1.2)
    axes[2].annotate("unmodified", (0.02, base_speed), xycoords=("axes fraction", "data"), fontsize=8, color=INK2,
                     va="bottom")
    titles = ("How much the actions change", "Steering toward the chunk that\nproduced the injected future",
              "Commanded arm speed")
    ylabels = (RELLAB, "steer (0 = none, 1 = that chunk)", "mean |translation command|\n(executed prefix)")
    for ax, t, yl in zip(axes, titles, ylabels):
        ax.set_title(t)
        ax.set_ylabel(yl)
        ax.set_xlabel("noise level of injected future (1 = pure noise = native)")
        ax.invert_xaxis()
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, out, "F3_oracle_injection")


def fig_depth(rows, out):
    own = [r for r in select(rows, experiment="video_depth") if r["condition"].startswith("depth/")]
    if not own:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ks = sorted({r["depth"] for r in own})
    stats = [m_ci([r for r in own if r["depth"] == k], REL) for k in ks]
    axes[0].errorbar(ks, [s[0] for s in stats], yerr=np.hstack([err(*s[:3]) for s in stats]), marker="o",
                     color=SERIES[0], capsize=2)
    joint = select(rows, experiment="video_depth", condition="joint_rollout")
    if joint:
        v = m_ci(joint, REL)[0]
        axes[0].axhline(v, color=SERIES[1], ls=(0, (4, 3)), lw=1.2)
        axes[0].annotate("full joint video+action rollout", (0.02, v), xycoords=("axes fraction", "data"), fontsize=8,
                         color=INK2, va="bottom")
    axes[0].axhline(1.0, color=MUTED, ls=(0, (1, 2)), lw=1)
    axes[0].set_xlabel("video denoising steps before the cache pass (0 = Faster-WAM native)")
    axes[0].set_ylabel(RELLAB)
    axes[0].set_title("Cleaner imagined future: how much the actions change")
    donor = [r for r in select(rows, experiment="video_depth") if r["condition"].endswith("/future")]
    if donor:
        stats = [m_ci([r for r in donor if r["depth"] == k], "steer") for k in ks]
        axes[1].errorbar(ks, [s[0] for s in stats], yerr=np.hstack([err(*s[:3]) for s in stats]), marker="o",
                         color=SERIES[2], capsize=2)
        axes[1].set_ylim(bottom=0)
    axes[1].set_xlabel("video denoising steps for the other instruction's future")
    axes[1].set_ylabel("steer toward other instruction's chunk")
    axes[1].set_title("Redirect strength vs how denoised the swapped future is")
    fig.tight_layout()
    save(fig, out, "F4_video_depth")


def fig_seed_average(rows, out):
    rs = select(rows, experiment="seed_average")
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for suffix, color, label in (("", SERIES[0], "vs unmodified chunk"),
                                 ("/a_vs_b", SERIES[1], "two disjoint seed sets vs each other")):
        members = [r for r in rs if r["condition"].endswith(suffix) and (suffix or not r["condition"].endswith("a_vs_b"))]
        ns = sorted({r["n_seeds"] for r in members})
        stats = [m_ci([r for r in members if r["n_seeds"] == n], REL) for n in ns]
        ax.errorbar(ns, [s[0] for s in stats], yerr=np.hstack([err(*s[:3]) for s in stats]), marker="o", color=color,
                    label=label, capsize=2)
        if suffix and stats:
            first = stats[0][0]
            ax.plot(ns, [first / np.sqrt(n) for n in ns], color=color, ls=(0, (1, 2)), lw=1, label="1/sqrt(n) guide")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("video seeds averaged into the cache")
    ax.set_ylabel(RELLAB)
    ax.set_title("Averaging the cache over video seeds")
    ax.axhline(1.0, color=MUTED, ls=(0, (4, 3)), lw=1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "F5_seed_average")


RETIME_LABELS = {"rerope_identity": "re-rotate in place (numerical floor)", "slot_permute": "move tokens, keep time (no-op)",
                 "swap12": "reverse future order", "dup1": "freeze: frame 2 := frame 1",
                 "dup2": "skip: frame 1 := frame 2", "collapse_t1": "both future frames at time 1",
                 "collapse_t2": "both future frames at time 2", "shift_plus1": "push future one frame later",
                 "swap01": "swap now and first future frame"}


def fig_time_order(rows, out):
    own = [r for r in select(rows, experiment="time_order") if not r["condition"].startswith("p")]
    if not own:
        return
    names = [n for n in RETIME_LABELS if any(r["retime"] == n for r in own)]
    layers = sorted({str(r["layer"]) for r in own}, key=lambda x: (x != "all", x))
    donor = [r for r in select(rows, experiment="time_order") if r["condition"].startswith("p")]
    fig, axes = plt.subplots(1, 2 if donor else 1, figsize=(13 if donor else 7, 0.42 * len(names) + 1.4), squeeze=False)
    ax = axes[0, 0]
    y = np.arange(len(names))[::-1]
    h = 0.8 / len(layers)
    for li, layer in enumerate(layers):
        for yi, n in zip(y, names):
            mean, lo, hi, _ = m_ci([r for r in own if r["retime"] == n and str(r["layer"]) == layer], REL)
            yy = yi + (len(layers) / 2 - li - 0.5) * h
            ax.barh(yy, mean, height=h * 0.9, color=SERIES[li], label=(f"layer {layer}" if yi == y[0] else None))
            ax.errorbar(mean, yy, xerr=err(mean, lo, hi), color=INK2, capsize=2, lw=1)
    ax.set_yticks(y, [RETIME_LABELS[n] for n in names])
    ax.axvline(1.0, color=MUTED, ls=(0, (4, 3)), lw=1.2)
    ax.set_xlabel(RELLAB.replace("\n", " "))
    ax.set_title("Edit the time labels of the scene's own imagined frames")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    if donor:
        dn = [n for n in RETIME_LABELS if any(r["retime"] == n for r in donor)]
        stats = [m_ci([r for r in donor if r["retime"] == n], "steer") for n in dn]
        hbars(axes[0, 1], [RETIME_LABELS[n] for n in dn], stats, [SERIES[2]] * len(dn),
              "steer toward the other instruction's chunk")
        axes[0, 1].set_title("Other instruction's future, then the same time edit")
    fig.tight_layout()
    save(fig, out, "F6_time_order")


# ---------------------------------------------------------------- heads


def fig_heads(rows, out):
    rs = [r for r in select(rows, experiment="heads") if r.get("head") is not None]
    if not rs:
        return
    layers = sorted({str(r["layer"]) for r in rs}, key=lambda x: (x == "all", x))
    fig, axes = plt.subplots(len(layers), 1, figsize=(11, 2.8 * len(layers)), squeeze=False)
    for ax, layer in zip(axes[:, 0], layers):
        members = [r for r in rs if str(r["layer"]) == layer]
        heads = sorted({r["head"] for r in members})
        stats = [m_ci([r for r in members if r["head"] == h], "steer") for h in heads]
        ax.bar(heads, [s[0] for s in stats], color=SERIES[0], width=0.7)
        ax.errorbar(heads, [s[0] for s in stats], yerr=np.hstack([err(*s[:3]) for s in stats]), fmt="none",
                    color=INK2, capsize=1.5, lw=0.8)
        whole = [r for r in select(rows, experiment="heads") if r.get("head") is None and str(r.get("layer")) == layer
                 and r["condition"].endswith("/future")]
        if whole:
            v = m_ci(whole, "steer")[0]
            ax.axhline(v, color=SERIES[1], ls=(0, (4, 3)), lw=1.2)
            ax.annotate(f"all {len(heads)} heads together: {v:.2f}", (len(heads) - 0.5, v), ha="right", va="bottom",
                        fontsize=8, color=INK2)
        ax.set_xticks(heads)
        ax.set_xlabel("attention head")
        ax.set_ylabel("steer")
        where = "layer " + layer if layer != "all" else "all 8 condition layers"
        ax.set_title(f"Swap one head's future K/V ({where}) toward another instruction")
    fig.tight_layout()
    save(fig, out, "H1_heads")


def fig_positions(rows, arrays, out):
    rs = select(rows, experiment="positions")
    if not rs:
        return
    units = unit_arrays(arrays, "heads")
    grid = None
    attn_maps = []
    for path in units.values():
        with np.load(path, allow_pickle=False) as d:
            grid = d["grid"].tolist()
            attn_maps.append(d["attention__base"])      # [layers, heads, S_video + S_action]
    frames, gh, gw = grid
    tpf = gh * gw
    steer = np.full(tpf, np.nan)
    for k in range(tpf):
        members = [r for r in rs if r["position"] == k]
        if members:
            steer[k] = m_ci(members, "steer")[0]
    attn = np.mean([a[-1].mean(0)[tpf:frames * tpf].reshape(frames - 1, tpf).sum(0) for a in attn_maps], axis=0)
    rho = float(np.corrcoef(np.argsort(np.argsort(steer)), np.argsort(np.argsort(attn)))[0, 1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    for ax, data, title, cmap in ((axes[0], steer, "Redirect power of each future position\n(steer, both future frames)",
                                   "Blues"),
                                  (axes[1], attn, "Action-query attention on each future position\n"
                                   f"(layer 28; Spearman with left map = {rho:.2f})", "Oranges")):
        im = ax.imshow(data.reshape(gh, gw), cmap=cmap)
        ax.axvline(gw / 2 - 0.5, color="white", lw=2)
        ax.set_xticks([gw / 4 - 0.5, 3 * gw / 4 - 0.5], ["third-person camera", "wrist camera"])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    save(fig, out, "H2_positions")


def fig_camera(rows, out):
    swaps = [r for r in select(rows, experiment="camera") if not r["condition"].startswith("knockout")]
    kos = [r for r in select(rows, experiment="camera") if r["condition"].startswith("knockout")]
    if not swaps and not kos:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    names = {"future@agent": "future, third-person cam", "future@wrist": "future, wrist cam",
             "first_frame@agent": "now, third-person cam", "first_frame@wrist": "now, wrist cam",
             "all@agent": "now + future, third-person", "all@wrist": "now + future, wrist",
             "future": "future, both cams", "first_frame": "now, both cams"}
    regions = [k for k in names if any(r["token_region"] == k for r in swaps)]
    if regions:
        hbars(axes[0], [names[k] for k in regions], [m_ci([r for r in swaps if r["token_region"] == k], "steer")
                                                     for k in regions],
              [SERIES[0] if "agent" in k else SERIES[1] for k in regions], "steer toward other instruction's chunk")
        axes[0].set_title("Swap one camera's tokens toward another instruction")
    regions = [k for k in names if any(r["token_region"] == k for r in kos)]
    if regions:
        hbars(axes[1], [names[k] for k in regions], [m_ci([r for r in kos if r["token_region"] == k], REL)
                                                     for k in regions],
              [SERIES[0] if "agent" in k else SERIES[1] if "wrist" in k else SERIES[2] for k in regions],
              RELLAB.replace("\n", " "), ref=1.0)
        axes[1].set_title("Hide tokens from the action head")
    fig.tight_layout()
    save(fig, out, "H3_cameras")


def fig_attention_mass(arrays, out):
    units = unit_arrays(arrays, "heads")
    if not units:
        return
    base_maps, grid = [], None
    for path in units.values():
        with np.load(path, allow_pickle=False) as d:
            base_maps.append(d["attention__base"].mean(1))   # [layers, S]
            grid = d["grid"].tolist()
    frames, gh, gw = grid
    tpf = gh * gw
    mean = np.mean(base_maps, axis=0)
    parts = {"current frame": mean[:, :tpf].sum(1), "imagined future": mean[:, tpf:frames * tpf].sum(1),
             "action tokens": mean[:, frames * tpf:].sum(1)}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(mean.shape[0])
    bottom = np.zeros_like(x, dtype=float)
    for (name, values), color in zip(parts.items(), (SERIES[1], SERIES[2], MUTED)):
        ax.bar(x, values, bottom=bottom, color=color, label=name, width=0.7, edgecolor="#fcfcfb", lw=1)
        bottom += values
    ax.set_xticks(x, [f"L{4 * i}" for i in x])
    ax.set_ylabel("share of action-query attention")
    ax.set_title("Where the action head looks, per condition layer")
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    save(fig, out, "H4_attention_mass")


def fig_object_projection(objects, out, dirs):
    """Sanity check of projected object positions on the raw agentview frame (two candidate conventions)."""
    shown = 0
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for d in map(Path, dirs):
        for obs_id, objs in objects.items():
            path = d / "observations" / f"{obs_id}.npz"
            if shown >= 3 or "_error" in objs or not path.exists():
                continue
            with np.load(path, allow_pickle=False) as f:
                image = f["agentview"]
            ax = axes[shown]
            ax.imshow(image)
            res = image.shape[0]
            for name, o in objs.items():
                r, c = o["raw_rc"]
                ax.plot(c, r, "o", ms=5, color=SERIES[0] if o["of_interest"] else SERIES[3], mec="white")
                ax.plot(res - 1 - c, res - 1 - r, "x", ms=5, color=SERIES[7])
            ax.set_title(obs_id, fontsize=8)
            ax.axis("off")
            shown += 1
    if shown:
        fig.suptitle("object projection check: o = as projected, x = rotated 180 degrees (raw camera frame)", fontsize=9)
        save(fig, out, "H5_object_projection_check")
    else:
        plt.close(fig)


# ---------------------------------------------------------------- axes


def fig_axes(rows, out):
    groups = [("denoise_steps", "steer", "Swap the other instruction's future only at some action denoising steps",
               "steer toward other instruction's chunk"),
              ("scaling", REL, "Scale the cached K (sharpness) or V (gain)", RELLAB.replace("\n", " ")),
              ("proprio", REL, "Give the model another observation's robot state", RELLAB.replace("\n", " ")),
              ("layout", "steer", "Same task, another object layout: swap its tokens", "steer toward that layout's chunk")]
    labels = {"all_steps": "all 10 steps", "first": "step 1 only", "early": "steps 1-3", "middle": "steps 4-7",
              "late": "steps 8-10", "not_first": "steps 2-10", "donor_native": "other instruction itself",
              "both": "both experts", "action_only": "action expert only", "video_only": "video expert only",
              "zeros_both": "zeros, both experts", "layout/all": "all tokens", "layout/first_frame": "current frame",
              "layout/future": "imagined future"}
    for experiment, metric, title, xlabel in groups:
        rs = select(rows, experiment=experiment)
        if not rs:
            continue
        conds = list(dict.fromkeys(r["condition"] for r in rs))
        stats = [m_ci([r for r in rs if r["condition"] == c], metric) for c in conds]
        fig, ax = plt.subplots(figsize=(7, 0.36 * len(conds) + 1.2))
        hbars(ax, [labels.get(c, c.replace("first_frame", "now").replace("/", ": ")) for c in conds], stats,
              [SERIES[2] if metric == "steer" else SERIES[0]] * len(conds), xlabel,
              ref=1.0 if metric == REL else None, ref_label="= new action noise" if metric == REL else None)
        ax.set_title(title)
        fig.tight_layout()
        save(fig, out, f"X_{experiment}")
    rs = select(rows, experiment="language")
    if rs:
        variants = list(dict.fromkeys(r["variant"] for r in rs))
        modes = [("both", "both experts get the new text"), ("text_only", "action expert only"),
                 ("cache_only", "video expert only (the cache)")]
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(variants) + 1.4))
        y = np.arange(len(variants))[::-1]
        h = 0.26
        for mi, (mode, label) in enumerate(modes):
            for yi, v in zip(y, variants):
                mean, lo, hi, _ = m_ci([r for r in rs if r["variant"] == v and r["mode"] == mode], REL)
                yy = yi + (1 - mi) * h
                ax.barh(yy, mean, height=h * 0.9, color=SERIES[mi], label=label if yi == y[0] else None)
                ax.errorbar(mean, yy, xerr=err(mean, lo, hi), color=INK2, capsize=2, lw=1)
        ax.set_yticks(y, variants)
        ax.axvline(1.0, color=MUTED, ls=(0, (4, 3)), lw=1.2)
        ax.set_xlabel(RELLAB.replace("\n", " "))
        ax.set_title("Change the instruction text")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        save(fig, out, "X_language")
    steps = select(rows, experiment="action_steps")
    frames = select(rows, experiment="video_frames")
    if steps or frames:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
        if steps:
            ns = sorted({r["n_steps"] for r in steps})
            for cond, color, label in (("native", SERIES[0], "vs the 10-step chunk"),
                                       ("video_seed_swap", SERIES[1], "new video seed (same step count)"),
                                       ("action_seed_resample", MUTED, "new action noise (same step count)")):
                stats = [m_ci(select(steps, condition=f"n{n}/{cond}"), "mean_step_l2") for n in ns]
                axes[0].errorbar(ns, [s[0] for s in stats], yerr=np.hstack([err(*s[:3]) for s in stats]), marker="o",
                                 color=color, label=label, capsize=2)
            axes[0].set_xscale("log", base=2)
            axes[0].set_xticks(ns, [str(n) for n in ns])
            axes[0].set_xlabel("action denoising steps")
            axes[0].set_ylabel("mean per-step L2 (normalized actions)")
            axes[0].set_title("Fewer or more action denoising steps")
            axes[0].legend(fontsize=8)
        if frames:
            conds = list(dict.fromkeys(r["condition"] for r in frames))
            hbars(axes[1], [c.replace("f", "", 1).replace("/", " frames: ").replace("_", " ") for c in conds],
                  [m_ci(select(frames, condition=c), REL) for c in conds], [SERIES[3]] * len(conds),
                  RELLAB.replace("\n", " "), ref=1.0)
            axes[1].set_title("Imagine a shorter or longer future")
        fig.tight_layout()
        save(fig, out, "X_steps_and_frames")


# ---------------------------------------------------------------- closed loop


def cl_label(text):
    t = text.split("#")[0]
    t = t.replace("swap:Lall/kv/future@task", "future K/V from the right instruction")
    t = t.replace("swap:L28/kv/future@task", "layer-28 future K/V from the right instruction")
    t = t.replace("swap:Lall/kv/first_frame@task", "current-frame K/V from the right instruction")
    t = t.replace("swap:Lall/kv/future@clean", "future K/V from the clean image")
    t = t.replace("swap:L28/kv/future@clean", "layer-28 future K/V from the clean image")
    t = t.replace("swap:Lall/kv/first_frame@clean", "current-frame K/V from the clean image")
    t = t.replace("swap:Lall/kv/all@clean", "all K/V from the clean image")
    for a, b in (("avgseed:", "cache averaged over seeds: "), ("denoise:", "video denoising steps: "),
                 ("stale:", "cache refreshed every n replans: "), ("joint", "full joint video+action rollout")):
        t = t.replace(a, b)
    t = t.replace("|prompt=", " | told task ").replace("|shift=", " | camera shift ")
    if t.startswith("switch@"):
        head, _, rest = t.partition(":")
        before, _, after = rest.partition("=>")
        t = f"{before or 'none'}  ->  {after}  (after {head[7:]} steps)"
    return t.replace("none", "unmodified")


def fig_closed_loop(closed, calib, out, name="CL_closed_loop"):
    if not closed and not calib:
        return
    for subset, suffix in ((calib, "_calibration"), (closed, "")):
        if not subset:
            continue
        tasks = list(dict.fromkeys((r["suite"], r["task_id"]) for r in subset))
        for suite, task in tasks:
            rs = [r for r in subset if r["suite"] == suite and r["task_id"] == task]
            fig, ax = plt.subplots(figsize=(9, 0.38 * len(rs) + 1.3))
            y = np.arange(len(rs))[::-1]
            for yi, r in zip(y, rs):
                lo, hi = wilson(r["successes"], r["trials"])
                ax.barh(yi, r["success_rate"], color=SERIES[0], height=0.62)
                ax.errorbar(r["success_rate"], yi, xerr=[[r["success_rate"] - lo], [hi - r["success_rate"]]],
                            color=INK2, capsize=2, lw=1)
                ax.annotate(f"{r['successes']}/{r['trials']}", (1.02, yi), xycoords=("axes fraction", "data"),
                            va="center", fontsize=8, color=INK2)
            ax.set_yticks(y, [cl_label(r["condition"]) for r in rs], fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_xlabel("success rate (95% Wilson interval)")
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{suite} task {task}: \"{rs[0]['env_instruction']}\"", fontsize=10)
            fig.tight_layout()
            save(fig, out, f"{name}{suffix}_{suite}_t{task}")


# ---------------------------------------------------------------- tables


def tables(rows, recs, closed, calib, out):
    lines = ["# Stage-3 tables", "", "Mean [95% CI over observations]. `rel` = change / new-action-noise change.", ""]
    if rows:
        lines += ["| experiment | condition | n | rel change | steer | target dist | pos speed |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        keyed = {}
        for r in rows:
            keyed.setdefault((r["experiment"], r["condition"].split("/", 1)[1] if r["condition"].startswith("p")
                              and r["condition"][1:2].isdigit() else r["condition"]), []).append(r)
        for (exp, cond), members in keyed.items():
            if exp == "positions":
                continue
            cells = []
            for metric in (REL, "steer", "target_mean_step_l2", "pos_speed"):
                mean, lo, hi, n = m_ci(members, metric)
                cells.append("" if not np.isfinite(mean) else f"{mean:.3f} [{lo:.3f}, {hi:.3f}]")
            lines.append(f"| {exp} | {cond} | {len(members)} | " + " | ".join(cells) + " |")
    if recs:
        lines += ["", "## Predicted vs real future (latent space)", ""]
        for key in [k for k in recs[0] if k not in ("unit", "donor", "obs_id")]:
            mean, lo, hi, n = m_ci([{"obs_id": r["obs_id"], "v": r[key]} for r in recs], "v")
            lines.append(f"- {key}: {mean:.3f} [{lo:.3f}, {hi:.3f}] (n={n})")
    for title, subset in (("Closed-loop calibration", calib), ("Closed loop", closed)):
        if subset:
            lines += ["", f"## {title}", "", "| suite | task | condition | successes | rate |", "| --- | --- | --- | --- | --- |"]
            lines += [f"| {r['suite']} | {r['task_id']} | {cl_label(r['condition'])} | {r['successes']}/{r['trials']} "
                      f"| {r['success_rate']:.2f} |" for r in subset]
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'tables.md'}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--drop", nargs="*", default=[], help="experiment/condition rows to leave out (known-bad rows)")
    p.add_argument("--decode-units", nargs="*", help="observation ids to show in the decoded-future figures")
    a = p.parse_args(argv)
    out = a.out or Path(a.dirs[0]) / "figures"
    rows, closed, calib, arrays, futures, objects = load(a.dirs)
    drop = set(a.drop)
    rows = [r for r in rows if f"{r['experiment']}/{r['condition']}" not in drop]
    recs = []
    if rows:
        fig_decoded(arrays, futures, out, wanted=a.decode_units)
        recs = fig_alignment(arrays, out)
        fig_oracle(rows, out)
        fig_depth(rows, out)
        fig_seed_average(rows, out)
        fig_time_order(rows, out)
        fig_heads(rows, out)
        fig_positions(rows, arrays, out)
        fig_camera(rows, out)
        fig_attention_mass(arrays, out)
        fig_axes(rows, out)
    if objects:
        fig_object_projection(objects, out, a.dirs)
    fig_closed_loop(closed, calib, out)
    tables(rows, recs, closed, calib, out)


if __name__ == "__main__":
    main()
