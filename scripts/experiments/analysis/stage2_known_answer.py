"""Known-answer checks for replan_stage2 (plan weights alpha / beta, contrast call) on synthetic data.
Includes the 2026-11-21 review cases: readout gain, no information under unequal spread, unpartnered
high-leverage chunks, start-position leak into the partner null."""
import sys

import numpy as np

sys.path.insert(0, ".")
import replan_stage2 as S2  # noqa: E402

rng = np.random.default_rng(0)
NT, NE, NC = 4, 10, 10
offs = np.arange(1, 9) * 4                                                   # +4 ... +32
task = np.repeat(np.arange(NT), NE * NC)
ep = np.repeat(np.arange(NT * NE), NC)
t = np.tile(np.arange(NC) * 8, NT * NE)
fold = ep % 5
M = len(t)
w = (offs / 32.0)[None, :, None]
late = np.clip((offs - 8) / 24.0, 0, None)[None, :, None]
usual = rng.normal(0, 0.1, (NT, 1, 3)) * w[0]
pdev = rng.normal(0, 0.02, (M, 1, 3))
exe = usual[task] + pdev * w + rng.normal(0, 0.012, (M, 1, 3)) * late       # replanning keeps the spread small
own = exe + rng.normal(0, 0.03, (M, 1, 3)) * late                           # own plan wanders more
noise = lambda sd: rng.normal(0, sd, exe.shape)  # noqa: E731


def run(img, full, label, tt=t, real=None):
    r = {"act": exe, "img": img, "real": exe + noise(0.005) if real is None else real,
         "s_eef": rng.normal(0, 0.1, (M, 3)), "task": task, "t": tt, "fold": fold, "ep": ep, "offs": offs}
    rows = S2.interval_table(r, full, nb=300, n_perm=20, executed=8)
    dec = S2.decide(rows[-1])
    a, b, c = dec["alpha"], dec["beta"], dec["contrast"]
    print(f"{label}\n  +32: alpha {a['est']:+.2f} beta {b['est']:+.2f} contrast {c['est']:+.2f} "
          f"{np.round(c['ci95'], 2)} -> {dec['call']} | real-frame {dec['real_frame']} | null "
          f"{round(dec['perm_null']['alpha'], 3), round(dec['perm_null']['beta'], 3)} | top3 share "
          f"{dec['leverage']['top3_share']:.2f} | old toward {rows[-1]['toward']['est']:+.2f}")
    return rows, dec


cases = {
    "follows": (own + noise(0.01), "1) forecast = own plan + 1 cm", "follows its own plan", (1, 0)),
    "anticipates": (exe + noise(0.01), "2) forecast = replanned outcome + 1 cm", "anticipates later plans", (0, 1)),
    "noisy": (own + noise(0.04), "3) own plan + 4 cm readout noise", "follows its own plan", (1, 0)),
    "gain": (usual[task] + 0.3 * (own - usual[task]) + noise(0.01), "4) own plan through readout gain 0.3",
             "follows its own plan", (0.3, 0)),
    "noinfo": (usual[task] + noise(0.01), "5) no information (task-typical motion)", "inconclusive", (0, 0)),
}
ok = True
for name, (img, label, call, (a0, b0)) in cases.items():
    rows, dec = run(img, own, label)
    good = dec["call"] == call and abs(dec["alpha"]["est"] - a0) < 0.15 and abs(dec["beta"]["est"] - b0) < 0.15
    good &= abs(dec["real_frame"]["beta"] - 1) < 0.1 and abs(dec["real_frame"]["alpha"]) < 0.1
    good &= abs(dec["perm_null"]["alpha"]) < 0.05 and abs(dec["perm_null"]["beta"]) < 0.05
    good &= all("weights" not in x for x in rows[:2])                       # +4, +8: both futures ran the same steps
    print("  ", "PASS" if good else "FAIL")
    ok &= good

# 6) the review's leverage case: 3 episodes' last chunks alone in their (task, step) group with large
# own-vs-exec gaps the forecast tracks exactly; centring gives them zero weight, so the no-info call stands.
tt, img, full = t.copy(), usual[task] + noise(0.01), own.copy()
lone = np.flatnonzero(np.isin(ep, [0, 11, 22]) & (t == t.max()))
tt[lone] = 10_000 + ep[lone]
full[lone] = exe[lone] + rng.normal(0, 0.3, (len(lone), 1, 3)) * late
img[lone] = full[lone]
rows, dec = run(img, full, "6) unpartnered chunks with 30 cm gaps tracked exactly", tt=tt)
good = dec["call"] == "inconclusive"
print("  ", "PASS" if good else "FAIL")
ok &= good

try:                                                                         # 7) identical fork must fail loudly
    run(own + noise(0.01), exe, "7) fork identical to recording")
    ok = False
except ValueError as e:
    print("7) fork identical to recording -> raises:", e)
assert S2.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
print("known-answer checks:", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
