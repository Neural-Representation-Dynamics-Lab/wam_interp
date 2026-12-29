"""Rebuild figures/branches.png from numbers/idm_id_conf.json, idm_id_sens.json and idm_id_varcomp.json.

    python figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).parent
C1, C2, C3 = "#483e8c", "#1b76d2", "#dc8969"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
load = lambda f: json.loads((here / "numbers" / f).read_text())
conf, sens, var = load("idm_id_conf.json"), load("idm_id_sens.json"), load("idm_id_varcomp.json")

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})

# (a) crossed minus matched, against the spread between real outcomes
c2, rr = sens["c2_t"], conf["c2"]["real_real_msd"]
a.bar([0], [c2["value"]], color=C2, width=0.55)
a.errorbar([0], [c2["value"]], yerr=[[c2["value"] - c2["ci"][0]], [c2["ci"][1] - c2["value"]]], color="black",
           capsize=4, lw=1)
a.bar([1], [rr["value"]], color="0.75", width=0.55)
a.set_xticks([0, 1], ["crossed - matched", "real vs real\n(other video seed)"])
a.set_ylabel("mean squared pixel difference")
a.set_yticks([0, 50, 100, 150, 200])
a.grid(axis="y", ls="--", lw=0.5, alpha=0.4)
a.set_title("a. outcome is closer to its own imagined video", fontsize=9, loc="left")

# (b) spread of the executed hand endpoint by source
sd = var["pooled_sd_px"]
names = [("video", "video seed", C1), ("action", "action seed", C3), ("resid", "residual", "0.6")]
b.barh(range(3), [sd[k] for k, _, _ in names], color=[c for _, _, c in names], height=0.55)
b.set_yticks(range(3), [n for _, n, _ in names])
b.invert_yaxis()
b.set_xlabel("sd of executed hand endpoint (px at 224)")
b.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
b.grid(axis="x", ls="--", lw=0.5, alpha=0.4)
b.set_title(f"b. video seed: {var['share_video']['value']:.0%} of endpoint variance", fontsize=9, loc="left")

fig.suptitle("Fast-WAM IDM, LIBERO-10, 20 episodes, 253 restored states x 4 video x 2 action seeds",
             fontsize=8.5, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(here / "figures/branches.png", dpi=200)
