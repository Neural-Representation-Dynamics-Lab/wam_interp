"""Rebuild figures/sem2b_result.png from numbers/sem2b.json. Usage: python figures.py [--out DIR]"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(here / "figures"))
out = Path(ap.parse_args().out)
out.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = ["#483e8c", "#1b76d2", "#dc8969"]
d = json.loads((here / "numbers" / "sem2b.json").read_text())
ctx = d["context"]

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})

# Left: toward per N1 cell. Target removed vs other object removed, from the future only, the present only, or both.
groups = [("future only\n(O0F1)", "O0F1"), ("present only\n(O1F0)", "O1F0"), ("both\n(O1F1)", "O1F1")]
m0, lo0, hi0 = ctx["toward_O0F0"]
a.axhspan(lo0, hi0, color="0.88", zorder=0)
a.axhline(m0, color="0.4", lw=1, label=f"unedited O0F0 {m0:.3f}")
for x, (lab, cell) in enumerate(groups):
    for k, (suf, c, name) in enumerate((("T", C[2], "target removed"), ("O", C[1], "other object removed"))):
        m, lo, hi = ctx[f"toward_{cell}{suf}"]
        xx = x + (k - 0.5) * 0.3
        a.errorbar(xx, m, yerr=[[m - lo], [hi - m]], fmt="o", color=c, capsize=3, label=name if x == 0 else None)
a.set_xticks(range(3), [g[0] for g in groups])
a.set_xlim(-0.6, 2.6)
a.set_ylim(0.5, 1.0)
a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
a.set_ylabel("toward (share of object separation)")
a.set_title("Object removal (N1), per cell")
a.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
a.grid(True, ls="--", alpha=0.3, axis="y")

# Right: the four pre-registered primaries and future-only target removal, against the SESOI band.
rows = [("N1 consistent C\n(target vs other, both)", d["N1"]["C"], C[2]),
        ("N1 mismatch M", d["N1"]["M"], C[2]),
        ("N2 consistent C\n(arm vs scene tint, both)", d["N2"]["C"], C[0]),
        ("N2 mismatch M", d["N2"]["M"], C[0]),
        ("Target removed from future\nonly (O0F1T - O0F0)", ctx["dF_T"], C[1])]
b.axvspan(-0.05, 0.05, color="0.9", zorder=0, label="SESOI ±0.05")
for y, (n, (m, lo, hi), c) in enumerate(rows):
    b.errorbar(m, -y, xerr=[[m - lo], [hi - m]], fmt="o", color=c, capsize=3)
b.axvline(0, color="0.5", lw=0.8)
b.set_yticks([-y for y in range(len(rows))], [r[0] for r in rows])
b.set_xlim(-0.3, 0.1)
b.set_xticks([-0.3, -0.2, -0.1, 0, 0.1])
b.set_xlabel("difference in toward [95% CI]")
b.legend(loc="lower left", frameon=False, fontsize=8)
b.set_title("Primaries (first four) and future-only removal")
b.grid(True, ls="--", alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(out / "sem2b_result.png", dpi=150)
plt.close(fig)
