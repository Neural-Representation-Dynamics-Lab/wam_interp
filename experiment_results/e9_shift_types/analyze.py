"""E9: which types of shift cost a policy most when its imagined future is taken away?

No new episode. Reads the saved E7 runs of Fast-WAM and Faster-WAM in this repo. The episodes of Long-WAM and LingBot-VA are
not in the repo yet, so their successes per type and per task are copied from the Results Log (E7.23, E7.24). The runs with a
drawn future on the same variants are those of e1_e3_future_edits.
Writes results.json and lost_share.png.
"""

import itertools
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
sys.path.insert(0, str(RESULTS / "fastwam_e7_validity"))
from analyze_validity import sign_flip_p  # noqa: E402

DRAWS = 10_000
TYPES = ["Sensor Noise", "Background Textures", "Camera Viewpoints", "Language Instructions", "Objects Layout",
         "Robot Initial States", "Light Conditions"]
# "without": first_frame on Fast-WAM, 90% of the first future frame hidden on Faster-WAM.
# "control": the future is kept, and the action change that "without" made in another state is added (own bank per arm).
# "replay": the same, with the changes of one recorded episode added in their order.
RUNS = {
    "Fast-WAM": {
        "ood": {"normal": ["fastwam_e7_seeds/ood/normal"], "without": ["fastwam_e7_first_frame/runs/ood/first_frame"],
                "control": ["fastwam_e7_action_change/runs/ood/inject_oodbank"],
                "replay": ["fastwam_e7_action_change/runs/ood/seq_oodbank"]},
        "id": {"normal": ["fastwam_e7_normal/id/normal", "fastwam_e7_first_frame_id/runs/id/normal"],
               "without": ["fastwam_e7_first_frame/runs/id/first_frame", "fastwam_e7_first_frame_id/runs/id/first_frame"],
               "control": ["fastwam_e7_action_change/runs/id/inject_idbank"]}},
    "Faster-WAM": {
        "ood": {"normal": ["fasterwam_e7_pilot/ood/normal"], "without": ["fasterwam_e7_partial/ood/future1_mask_90"],
                "control": ["fasterwam_e7_action_change/ood/inject_oodbank"],
                "replay": ["fasterwam_e7_action_change/ood/seq_oodbank"]},
        "id": {"normal": ["fasterwam_e7_pilot/id/normal"], "without": ["fasterwam_e7_partial/id/future1_mask_90"],
               "control": ["fasterwam_e7_action_change/id/inject_idbank"]}},
}
# Successes in the order of TYPES (40 episodes each), of tasks 0 to 9, and on ID (100 episodes). Results Log, E7_details.
LOGGED = {
    "Long-WAM": {"type": {"normal": [28, 24, 28, 38, 39, 34, 38], "without": [16, 10, 15, 29, 29, 24, 35],
                          "control": [21, 18, 28, 28, 26, 27, 26]},
                 "task": {"normal": [33, 30, 26, 29, 36, 14, 29, 6, 9, 17], "without": [23, 25, 23, 16, 29, 11, 12, 6, 2, 11]},
                 "id": {"normal": 100, "without": 58, "control": 73}},
    "LingBot-VA": {"type": {"normal": [28, 31, 22, 39, 35, 32, 38], "without": [14, 19, 16, 29, 22, 26, 31],
                            "control": [15, 19, 18, 28, 28, 28, 26]},
                   "task": {"normal": [28, 29, 35, 31, 33, 13, 26, 5, 8, 17], "without": [14, 21, 23, 22, 29, 12, 18, 3, 2, 13]},
                   "id": {"normal": 98, "without": 73, "control": 68}},
}
PUBLISHED = {"Fast-WAM": (525, 355, 475, 249, 241, 242), "Faster-WAM": (103, 30, 80, 50, 33, 39),
             "Long-WAM": (229, 158, 174), "LingBot-VA": (225, 157, 162)}  # the totals of E7.2, E7.19, E7.21, E7.23, E7.24


def load(folders):
    """{(unit, seed): success} and {variant: (type, level, name)}."""
    out, variants = {}, {}
    for path in (p for folder in folders for p in sorted((RESULTS / folder).glob("*.json"))):
        report = json.loads(path.read_text())
        for t in report["trials"]:
            ood = report["benchmark"] == "libero_plus"
            key = (t["task_id"] if ood else (t["task_id"], t["trial_index"])), report["config"]["seed"]
            if key in out:
                raise SystemExit(f"{key} appears twice in {folders}")
            out[key] = bool(t["success"])
            if ood:
                variants[t["task_id"]] = t["category"], t["difficulty_level"], t["name"]
    return out, variants


def arm(conditions):
    """Units, success rate per unit and condition, episodes per unit, variants."""
    runs = {c: load(folders) for c, folders in conditions.items()}
    keys = set(runs["normal"][0])
    units, seeds = sorted({u for u, _ in keys}), sorted({s for _, s in keys})
    if any(set(r) != set(itertools.product(units, seeds)) for r, _ in runs.values()):
        raise SystemExit("the conditions do not cover the same episodes")
    return units, {c: np.array([np.mean([r[u, s] for s in seeds]) for u in units]) for c, (r, _) in runs.items()}, len(seeds), runs["normal"][1]


def share(top, bottom):
    return 100 * top.sum(-1) / bottom.sum(-1)


def summary(rate, rng):
    """Success, the share of the normal successes that is lost, and the part of it beyond the control, over units."""
    n, w, c = (rate[k] for k in ("normal", "without", "control"))
    pick = rng.integers(0, len(n), (DRAWS, len(n)))
    pick = pick[n[pick].sum(1) > 0]
    interval = lambda x: [round(v, 1) for v in np.percentile(share(x[pick], n[pick]), [2.5, 97.5])]
    return {**{f"{k} %": round(100 * rate[k].mean(), 1) for k in rate},
            "lost %": round(share(n - w, n), 1), "lost interval": interval(n - w),
            "control lost %": round(share(n - c, n), 1),
            "beyond control": round(share(c - w, n), 1), "beyond control interval": interval(c - w)}


def spread_p(rate, label, strata, rng, points):
    """Do the groups in label differ? Labels are shuffled inside each stratum."""
    lost, base = rate["normal"] - rate["without"], np.ones(len(label)) if points else rate["normal"]
    names, groups = np.unique(label), [np.flatnonzero(strata == s) for s in np.unique(strata)]

    def spread(l):
        weight = np.array([base[l == k].sum() for k in names])
        mean = np.array([lost[l == k].sum() for k in names]) / np.where(weight, weight, 1)
        return (weight * (mean - lost.sum() / base.sum()) ** 2).sum()
    seen, count = spread(label), 0
    for _ in range(DRAWS):
        new = label.copy()
        for g in groups:
            new[g] = label[rng.permutation(g)]
        count += spread(new) >= seen - 1e-12
    return (count + 1) / (DRAWS + 1)


def explained(values, label):
    return sum((label == k).sum() * (values[label == k].mean() - values.mean()) ** 2 for k in np.unique(label)) / ((values - values.mean()) ** 2).sum()


def agreement(rows, rng):
    """Kendall's W over the models, p from shuffling every model's ranks, mean rank (7 = loses most)."""
    ranks = np.array([[(r < v).sum() + ((r == v).sum() + 1) / 2 for v in r] for r in np.round(rows, 6)])
    m, n = ranks.shape
    w = lambda total: 12 * ((total - m * (n + 1) / 2) ** 2).sum(-1) / (m * m * (n ** 3 - n))
    null = w(sum(rng.permuted(np.tile(r, (DRAWS, 1)), axis=1) for r in ranks))
    return {"W": round(float(w(ranks.sum(0))), 2), "p": round(float(((null >= w(ranks.sum(0)) - 1e-9).sum() + 1) / (DRAWS + 1)), 4),
            "mean rank": dict(zip(TYPES, ranks.mean(0).round(2).tolist()))}


def drawn(kind, task, units, rng):
    """Fast-WAM acting on drawn futures, seeds 42 and 43: what does it cost to delete or to shift the arm in them?"""
    def read(path):
        records = json.loads((RESULTS / "e1_e3_future_edits" / path).read_text())
        return np.array([np.mean([records[f"v{u}_{s}"]["success"] for s in (42, 43)]) for u in units])
    normal, out = read("4_edited_future_episodes/episodes/fastwam/unedited.json"), {}
    for name, path in (("arm deleted", "7_arm_or_objects/episodes/fastwam/no_arm.json"), ("arm drifts 3 cm", "4_edited_future_episodes/episodes/fastwam/arm.json")):
        rate, rows = {"normal": normal, "without": read(path)}, {}
        for t in TYPES:
            n, w = (100 * rate[c][kind == t] for c in ("normal", "without"))
            draws = (n - w)[rng.integers(0, len(n), (DRAWS, len(n)))].mean(1)
            rows[t] = {"unedited %": round(n.mean(), 1), "edited %": round(w.mean(), 1), "points lost": round((n - w).mean(), 1),
                       "interval": [round(v, 1) for v in np.percentile(draws, [2.5, 97.5])]}
        out[name] = {**rows, "types differ, points lost": spread_p(rate, kind, np.zeros(len(units)), rng, True),
                     "the same within tasks": spread_p(rate, kind, task, rng, True)}
    return out


def main():
    rng = np.random.default_rng(0)
    originals = {t["task_id"]: t["name"] for p in (RESULTS / "fastwam_e7_normal/id/normal").glob("*.json") for t in json.loads(p.read_text())["trials"]}
    out, lost, control, replay, from_tasks = {"models": {}, "tests": {}}, {}, {}, {}, {}
    for model, arms in RUNS.items():
        units, rate, seeds, variants = arm(arms["ood"])
        _, id_rate, id_seeds, _ = arm(arms["id"])
        totals = tuple(round(r[c].sum() * s) for r, s in ((rate, seeds), (id_rate, id_seeds)) for c in ("normal", "without", "control"))
        assert totals == PUBLISHED[model], totals
        kind, level = (np.array([variants[u][i] for u in units]) for i in (0, 1))
        task = np.array([next(k for k, name in originals.items() if variants[u][2].startswith(name)) for u in units])
        rows = {t: summary({c: r[kind == t] for c, r in rate.items()}, rng) for t in TYPES}
        points = rate["normal"] - rate["without"]
        p = {t: sign_flip_p([round(float(seeds * v)) for v in points[kind == t]]) for t in TYPES}
        worst = 0  # Holm over the seven types
        for i, t in enumerate(sorted(TYPES, key=p.get)):
            worst = max(worst, min(1, (7 - i) * p[t]))
            rows[t]["p of the points lost, Holm"] = round(worst, 4)
        by_task = {c: np.array([rate[c][task == t].mean() for t in range(10)]) for c in ("normal", "without")}
        out["models"][model] = {"episodes per type": 20 * seeds, **rows, "all types": summary(rate, rng), "ID": summary(id_rate, rng),
                                **{f"level {k}": summary({c: r[level == k] for c, r in rate.items()}, rng) for k in (2, 4)}}
        out["tests"][model] = {
            "types differ, share lost": spread_p(rate, kind, np.zeros(140), rng, False), "the same within tasks": spread_p(rate, kind, task, rng, False),
            "types differ, points lost": spread_p(rate, kind, np.zeros(140), rng, True), "the same within tasks, points": spread_p(rate, kind, task, rng, True),
            "tasks differ within types, points lost": spread_p(rate, task, kind, rng, True),
            "variance of the points lost explained by type": round(explained(points, kind), 3), "by task": round(explained(points, task), 3)}
        lost[model], control[model] = ([rows[t][k] for t in TYPES] for k in ("lost %", "control lost %"))
        replay[model] = [float(share((rate["normal"] - rate["replay"])[kind == t], rate["normal"][kind == t])) for t in TYPES]
        mix = np.array([[((kind == t) & (task == k)).sum() for k in range(10)] for t in TYPES])
        from_tasks[model] = 100 * (1 - (mix @ by_task["without"]) / (mix @ by_task["normal"]))
    for model, logged in LOGGED.items():
        n, w, c = (np.array(logged["type"][k]) for k in ("normal", "without", "control"))
        assert (n.sum(), w.sum(), c.sum()) == PUBLISHED[model] and sum(logged["task"]["normal"]) == n.sum() and sum(logged["task"]["without"]) == w.sum()
        lost[model], control[model] = (100 * (1 - w / n)).round(1).tolist(), (100 * (1 - c / n)).round(1).tolist()
        out["models"][model] = {"episodes per type": 40, **{t: {"normal %": 2.5 * int(n[i]), "without %": 2.5 * int(w[i]), "control %": 2.5 * int(c[i]), "lost %": lost[model][i],
                                "control lost %": control[model][i], "beyond control": round(float(100 * (c[i] - w[i]) / n[i]), 1)} for i, t in enumerate(TYPES)},
                                "ID": {"lost %": round(100 * (1 - logged["id"]["without"] / logged["id"]["normal"]), 1), "control lost %": round(100 * (1 - logged["id"]["control"] / logged["id"]["normal"]), 1)}}
        n, w = (np.array(logged["task"][k]) / (2 * mix.sum(0)) for k in ("normal", "without"))  # same variants on every model
        from_tasks[model] = 100 * (1 - (mix @ w) / (mix @ n))
    for d in out["models"].values():  # grouped after the results were seen
        n, w = (np.array([d[t][k] for t in TYPES]) for k in ("normal %", "without %"))
        d["lost %, noise + background + camera"], d["lost %, the other four"] = (round(float(100 * (1 - w[g].sum() / n[g].sum())), 1) for g in (slice(3), slice(3, 7)))
    L, C, E = (np.array([d[m] for m in PUBLISHED]) for d in (lost, control, from_tasks))
    R = np.array([replay.get(m, control[m]) for m in PUBLISHED])
    out["agreement of the four models"] = {"share lost": agreement(L, rng), "share lost beyond the control": agreement(L - C, rng),
                                           "share lost beyond the replayed control (Fast-WAM, Faster-WAM) or the control": agreement(L - R, rng),
                                           "share lost beyond what the task mix predicts": agreement(L - E, rng), "control only": agreement(C, rng)}
    out["Fast-WAM on drawn futures"] = drawn(kind, task, units, rng)
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def figure(out):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
    fig, axes = plt.subplots(1, 4, figsize=(9, 3.3), sharey=True, layout="constrained")
    y = np.arange(7)[::-1]
    for ax, (model, d) in zip(axes, out["models"].items()):
        x = [d[t]["lost %"] for t in TYPES]
        if "lost interval" in d[TYPES[0]]:
            low, high = zip(*(d[t]["lost interval"] for t in TYPES))
            ax.hlines(y, low, high, color="#2A6F97", lw=1.5)
        ax.plot(x, y, "o", color="#2A6F97", ms=6, label="future removed (Fast-WAM) or mostly hidden")
        ax.plot([d[t]["control lost %"] for t in TYPES], y, "D", mfc="white", mec="#6B6B6B", ms=5, label="control: action change of that size")
        ax.axvline(d["ID"]["lost %"], color="#B5541C", lw=1, ls="--", label="the same in normal scenes")
        ax.set(title=model, xlim=(-38, 104), xticks=[0, 25, 50, 75, 100])
        ax.grid(axis="x", color="#E3E3E3", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [t.replace("Background Textures", "Background").replace(" Conditions", "").replace(" Instructions", "").replace(" Viewpoints", "")
                           .replace("Objects Layout", "Object layout").replace("Robot Initial States", "Robot start").replace("Sensor Noise", "Sensor noise") for t in TYPES])
    fig.supxlabel("Share of the normal successes that is lost, %", fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    return fig


if __name__ == "__main__":
    fig = figure(main())
    fig.savefig(HERE / "lost_share.png")
