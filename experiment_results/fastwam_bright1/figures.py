"""Rebuild figures/brightness.png and numbers/group_means.json from numbers/bright1_conf.json.

    python figures.py
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
LIGHT = "Light Conditions"
C_LIGHT, C_OTHER, C_RT = "#dc8969", "#1b76d2", "#483e8c"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

d = json.loads((here / "numbers/bright1_conf.json").read_text())
per = defaultdict(lambda: defaultdict(list))  # (is_light, variant) -> measure -> [value per seed]
for r in d["rows"]:
    for k in ("b_mid", "b", "rt"):
        per[(r["factor"] == LIGHT, r["variant"])][k].append(r[k])
means = {g: {k: [float(np.mean(v[k])) for (l, _), v in per.items() if l == (g == "light")] for k in ("b_mid", "b", "rt")}
         for g in ("light", "other")}  # per-variant means, seeds averaged
(here / "numbers/group_means.json").write_text(json.dumps(
    {g: {"n_variants": len(m["b"]), **{k: float(np.mean(v)) for k, v in m.items()},
         "b_range": [min(m["b"]), max(m["b"])]} for g, m in means.items()}, indent=1))

fig, ax = plt.subplots(figsize=(6.4, 3.2))
rng = np.random.default_rng(0)
cols = [("b_mid", "imagined, +4 steps"), ("b", "imagined, +8 steps"), ("rt", "encoder round trip, +8")]
for i, (k, _) in enumerate(cols):
    for j, (g, c) in enumerate((("other", C_OTHER), ("light", C_LIGHT))):
        x = i + (j - 0.5) * 0.36
        v = means[g][k]
        ax.scatter(x + rng.uniform(-0.07, 0.07, len(v)), v, s=14, color=c, alpha=0.75, lw=0,
                   label=None if i else (f"Light Conditions ({len(v)} variants)" if g == "light"
                                         else f"other OOD factors ({len(v)} variants)"))
        ax.plot([x - 0.12, x + 0.12], [np.mean(v)] * 2, color="black", lw=1.6)
ax.axhline(1.0, color="0.5", lw=0.8)
ax.set_xticks(range(3), [c[1] for c in cols])
ax.set_ylabel("imagined / executed brightness")
ax.set_yticks([0.95, 1.0, 1.05, 1.1, 1.15])
ax.set_ylim(0.93, 1.17)
ax.grid(axis="y", ls="--", lw=0.5, alpha=0.4)
ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.set_title("Fast-WAM IDM, LIBERO-Plus, 94 episodes: dots are variants (seeds averaged), bars are group means",
             fontsize=8.5, loc="left")
fig.tight_layout()
fig.savefig(here / "figures/brightness.png", dpi=200)
print(json.loads((here / "numbers/group_means.json").read_text()))
