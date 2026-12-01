#!/usr/bin/env python3
"""Imagined vs actual EEF trajectories: probe analysis, figures, summary.json and tables.md.

    python scripts/experiments/plot_traj.py <results dir> [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_future import INK2, MUTED, SERIES, err, plt, save  # noqa: E402  (shared style)

from wam_interp.experiments.traj import PREDICTORS, SHIFTS, analyze, load_episodes, summarize  # noqa: E402

LABELS = {"img": "imagined (own seed)", "sib": "imagined (other video seed)", "fc": "current-state forecaster",
          "velocity": "constant velocity", "nearest": "nearest same-phase state", "task_mean": "task x phase mean",
          "persistence": "no motion", "real": "probe on real frames (ceiling)", "cln": "imagined from the clean image"}
COLOR = dict(zip(PREDICTORS, SERIES))


def bars(ax, keys, stats, xlabel, colors=None, ref=None):
    y = np.arange(len(keys))[::-1]
    for yi, k, (m, lo, hi) in zip(y, keys, stats):
        ax.barh(yi, m, color=(colors or COLOR).get(k, MUTED), height=0.62)
        ax.errorbar(m, yi, xerr=err(m, lo, hi), color=INK2, capsize=2, lw=1)
    ax.set_yticks(y, [LABELS.get(k, k) for k in keys])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    if ref is not None:
        ax.axvline(ref, color=MUTED, ls=(0, (4, 3)), lw=1.2)


def fig_error(s, out):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k in PREDICTORS:
        m, lo, hi = (np.array([e[i] for e in s["error_cm"][k]]) for i in range(3))
        ax.plot(s["steps"], m, color=COLOR[k], lw=2, marker="o", ms=4, label=LABELS[k])
        ax.fill_between(s["steps"], lo, hi, color=COLOR[k], alpha=0.12, lw=0)
    ax.set_xlabel("env steps ahead")
    ax.set_ylabel("EEF displacement error (cm)")
    ax.set_title("How far is each prediction from where the arm actually went?")
    ax.legend(fontsize=8, frameon=False)
    save(fig, out, "T1_error_vs_step")


def fig_direction(s, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    keys = [k for k in PREDICTORS if k != "persistence"]
    last = str(s["steps"][-1])
    bars(axes[0], keys, [s["cos"][k][last] for k in keys], f"cosine(predicted, actual displacement) at +{last}", ref=0)
    axes[0].set_title("Direction of motion")
    keys = ["img", "velocity", "real"]
    bars(axes[1], keys, [s["departure_corr"][k]["obs"] for k in keys], f"corr of departures from task x phase (+{last})",
         ref=0)
    for yi, k in zip(np.arange(len(keys))[::-1], keys):
        _, lo, hi = s["departure_corr"][k]["null"]
        axes[1].plot([lo, hi], [yi, yi], color=MUTED, lw=5, alpha=0.6, solid_capstyle="butt")
    axes[1].set_title("Primary: episode-specific (grey: swap null)")
    pairs = {"img|cmd": "imagined vs executed chunk", "img|ko": "imagined vs chunk with future hidden",
             "img|alt": "imagined vs other action seed", "cmd|alt": "executed vs other action seed (ref)"}
    colors = dict(zip(pairs, SERIES[:3] + [MUTED]))
    y = np.arange(len(pairs))[::-1]
    for yi, (k, label) in zip(y, pairs.items()):
        m, lo, hi = s["commanded_cos"][k]
        axes[2].barh(yi, m, color=colors[k], height=0.62)
        axes[2].errorbar(m, yi, xerr=err(m, lo, hi), color=INK2, capsize=2, lw=1)
    axes[2].set_yticks(y, list(pairs.values()))
    axes[2].set_xlabel(f"cosine of commanded paths at +{last}")
    axes[2].set_title("Does agreement need the future tokens?")
    axes[2].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "T2_direction_primary_common_cause")


def fig_other(s, out):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    ts = s["time_shift"]
    axes[0].plot(ts["shifts_steps"], ts["error_cm"], color=SERIES[0], marker="o", lw=2)
    axes[0].axvline(0, color=MUTED, ls=(0, (4, 3)), lw=1)
    axes[0].set_xlabel("actual compared at step + shift")
    axes[0].set_ylabel("error (cm)")
    axes[0].set_title(f"Time shift (picked {ts['picked_on_even']:+d} on half)")
    keys = ["img", "sib", "real"]
    bars(axes[1], keys, [s["magnitude_ratio"][k] for k in keys], f"|predicted| / |actual| at +{s['steps'][-1]} (median)", ref=1)
    axes[1].set_title("Amount of motion")
    bars(axes[2], ["img", "real"], [s["gripper_corr"][k] for k in ("img", "real")], "corr of gripper change", ref=0)
    axes[2].set_title("Gripper (another property)")
    cal = s.get("calibration_cm", {})
    sig = [k for k in cal if k != "real"]
    axes[3].plot([float(k) for k in sig], [cal[k] for k in sig], color=SERIES[0], marker="o", lw=2)
    if "real" in cal:
        axes[3].axhline(cal["real"], color=MUTED, ls=(0, (4, 3)), lw=1.2, label="probe on real frames")
        axes[3].legend(fontsize=8, frameon=False)
    axes[3].set_xlabel("noise on real future (1 = imagined)")
    axes[3].set_ylabel(f"error at +{s['steps'][-1]} (cm)")
    axes[3].set_title("Can the probe read a blurry future?")
    fig.tight_layout()
    save(fig, out, "T3_other_properties")


def fig_examples(res, out, n=4):
    pick = np.argsort(-np.linalg.norm(res["act"][:, -1], axis=-1))[:: max(1, len(res["act"]) // n)][:n]
    fig, axes = plt.subplots(1, len(pick), figsize=(4 * len(pick), 3.6), squeeze=False)
    for ax, i in zip(axes[0], pick):
        for k, ls in (("act", "-"), ("img", "--"), ("real", ":")):
            path = np.vstack([np.zeros(3), res[k][i]]) * 100
            ax.plot(path[:, 0], path[:, 1], ls, color={"act": "#0b0b0b", "img": COLOR["img"], "real": COLOR["real"]}[k],
                    lw=2, marker="o", ms=3, label={"act": "actual", "img": "imagined", "real": "probe on real"}[k])
        ax.set_title(f"{res['episodes'][res['ep'][i]]} t={res['t'][i]}", fontsize=9)
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("y (cm)")
        ax.set_aspect("equal", adjustable="datalim")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, out, "T4_examples")


def tables(s, out):
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"  # noqa: E731
    mid, last = len(s["steps"]) // 2 - 1, s["steps"][-1]
    lines = [f"chunks {s['chunks']}, episodes {s['episodes']}, probe held-out R2 per latent frame "
             f"{[round(r, 3) for r in s['probe_r2']]}", "",
             f"| predictor | error +{s['steps'][mid]} cm | error +{last} cm | cos +{last} |", "|---|---|---|---|"]
    for k in PREDICTORS:
        cos = f(s["cos"][k][str(s["steps"][-1])]) if k in s["cos"] else "-"
        lines.append(f"| {LABELS[k]} | {f(s['error_cm'][k][mid])} | {f(s['error_cm'][k][-1])} | {cos} |")
    lines += ["", "| test | value |", "|---|---|"]
    lines += [f"| departure corr {LABELS[k]} | {f(v['obs'])} (null {f(v['null'])}) |" for k, v in s["departure_corr"].items()]
    lines += [f"| gripper departure corr {LABELS[k]} | {f(v['obs'])} (null {f(v['null'])}) |"
              for k, v in s["gripper_departure_corr"].items()]
    for k, v in s["abs_departure_corr"].items():
        lines.append(f"| absolute departure corr {LABELS[k]} | {f(v['obs'])} (null {f(v['null'])}; given current "
                     f"{f(v['given_current'])}; given plan {f(v['given_plan'])}; R2 {s['abs_departure_r2'][k]:.3f}) |")
    lines += [f"| gripper absolute departure corr {LABELS[k]} | {f(v['obs'])} (null {f(v['null'])}) |"
              for k, v in s["gripper_abs_departure_corr"].items()]
    for k, v in s.get("swap", {}).items():
        lines.append(f"| follow ({k}) corr | {f(v['follow_corr'])} (null {f(v['follow_null'])}; change vs seed "
                     f"{f(v['change_vs_seed'])}; n {v['n']}) |")
    lines += [f"| probe check sigma {k} steer | {f(v['steer'])} (n {v['n']}) |" for k, v in s.get("probe_check", {}).items()]
    lines += [f"| commanded cos {k} | {f(v)} |" for k, v in s["commanded_cos"].items()]
    lines += [f"| magnitude ratio {LABELS[k]} | {f(v)} |" for k, v in s["magnitude_ratio"].items()]
    lines += [f"| gripper corr {LABELS[k]} | {f(v)} |" for k, v in s["gripper_corr"].items()]
    (out / "tables.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1, 1.0, 10.0],
                   help="Ridge penalties relative to the latent-frame dimension")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--perm", type=int, default=200, help="Swap-null permutations")
    args = p.parse_args(argv)
    out = args.out or args.results / "figures_traj"
    out.mkdir(parents=True, exist_ok=True)
    res = analyze(load_episodes(args.results), n_folds=args.folds, lams_rel=args.lams)
    s = summarize(res, n_boot=args.boot, n_perm=args.perm)
    s["shifts"] = list(SHIFTS)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    fig_error(s, out)
    fig_direction(s, out)
    fig_other(s, out)
    fig_examples(res, out)
    tables(s, out)
    print(json.dumps({k: s[k] for k in ("chunks", "episodes", "probe_r2", "departure_corr", "abs_departure_corr", "abs_departure_r2",
                                         "gripper_abs_departure_corr") + tuple(k for k in ("swap", "probe_check") if k in s)}, indent=2))


if __name__ == "__main__":
    main()
