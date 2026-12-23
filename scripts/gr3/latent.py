"""G2b (DiWA-style latent probe): a logistic probe per question on Wan2.2 VAE latents instead of pixels. Trained on the
rendered train starts, scored on the test starts and on CORR2 executed / round-trip / generated frames (each frame
resized to 224 and encoded alone). Generated frames are re-encoded from their decode: the model's own latents were not
saved, so this approximates probing them.

    python scripts/gr3/latent.py --data FRAMES --out OUT [--corr2 EP_DIR...]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from einops import reduce
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from corr2.load import episode, grid, upright
from gr3 import calib, codec, data, metrics

SIZE = 224


@torch.no_grad()
def encode(vae, imgs, bs):
    """list of PIL -> [N, 48 * 7 * 7] latent means pooled 2x2."""
    out = []
    for i in range(0, len(imgs), bs):
        x = np.stack([np.asarray(im.resize((SIZE, SIZE), Image.Resampling.BICUBIC)) for im in imgs[i:i + bs]])
        x = torch.as_tensor(x, device="cuda").float() / 127.5 - 1
        z = vae.encode(x.permute(0, 3, 1, 2)[:, :, None]).latent_dist.mean  # [B, 48, 1, 14, 14]
        out.append(reduce(z[:, :, 0], "b c (h 2) (w 2) -> b (c h w)", "mean").cpu().numpy())
    return np.concatenate(out)


def frame_feats(vae, rs):
    """{rollout index: [N, D]} for every rendered frame."""
    return {k: encode(vae, [r.image(i) for i in range(len(r.steps))], 32) for k, r in enumerate(rs)}


class Constant:
    def __init__(self, margin):
        self.margin = margin

    def decision_function(self, X):
        return np.full(len(X), self.margin)


def fit_score(F_tr, ex_tr, rs_tr, F_te, ex_te, rs_te):
    q_tr = np.array([rs_tr[k].questions[u] for k, u in zip(ex_tr["r"], ex_tr["u"])])
    q_te = np.array([rs_te[k].questions[u] for k, u in zip(ex_te["r"], ex_te["u"])])
    X_tr = np.stack([F_tr[k][i] for k, i in zip(ex_tr["r"], ex_tr["i"])])
    X_te = np.stack([F_te[k][i] for k, i in zip(ex_te["r"], ex_te["i"])])
    m, probes = np.zeros(len(q_te)), {}
    for q in sorted(set(q_te)):
        tr = q_tr == q
        if len(set(ex_tr["y"][tr])) < 2:  # task 8's stove starts on: the question is always true in the data
            probes[q] = Constant(10.0 if ex_tr["y"][tr][0] else -10.0)
        else:
            probes[q] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X_tr[tr], ex_tr["y"][tr])
        m[q_te == q] = probes[q].decision_function(X_te[q_te == q])
    return m, probes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corr2", nargs="+", default=[])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rs = data.load_dir(a.data)
    tr, te = [r for r in rs if r.split == "train"], [r for r in rs if r.split == "test"]
    vae = codec.vae("cuda")
    ex_tr, ex_te = data.examples(tr), data.examples(te)
    m, probes = fit_score(frame_feats(vae, tr), ex_tr, tr, frame_feats(vae, te), ex_te, te)
    summ = {"frame": metrics.summary(te, ex_te, m > 0, data.transitions(te)),
            "calibration": calib.report(m, ex_te["y"], np.array([te[k].state == 4 for k in ex_te["r"]]).astype(int))}
    out = {"margin": m, **{f"ex_{k}": v for k, v in ex_te.items()}, "rollouts": np.array([r.name for r in te])}
    if a.corr2:
        c = {"y": [], "q": [], **{s: [] for s in ("real", "rt", "imag")}}
        for f in sorted(p for d in a.corr2 for p in Path(d).glob("*.npz")):
            e = episode(f)
            g = grid(e)
            qs, y = data.units(e.task, e.meta["predicates"], e.pred[e.it[g]])
            for s in ("real", "rt", "imag"):
                ims = [Image.fromarray(upright(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")), e.cam))
                       for b in e.jpg[s][g]]
                X = encode(vae, ims, 32)  # [n, D]
                c[s].append(np.stack([probes[q].decision_function(X) if q in probes else np.full(len(X), np.nan)
                                      for q in qs], 1).ravel())
            c["y"].append(y.ravel())
            c["q"] += [q for _ in range(len(y)) for q in qs]
        c = {k: np.concatenate(v) if k != "q" else np.array(v) for k, v in c.items()}
        ok = ~np.isnan(c["real"])
        summ["corr2"] = {"n": int(ok.sum()), **{s: metrics.ba(c["y"][ok], c[s][ok] > 0) for s in ("real", "rt", "imag")}}
        out.update({f"corr2_{k}": v for k, v in c.items()})
    np.savez(a.out / "scores.npz", **out)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: summ[k] for k in summ if k != "frame"}, default=float))
    print("frame BA", summ["frame"]["ba_all"], "transition", summ["frame"]["transition"]["both_correct"], "/",
          summ["frame"]["transition"]["n"])


if __name__ == "__main__":
    main()
