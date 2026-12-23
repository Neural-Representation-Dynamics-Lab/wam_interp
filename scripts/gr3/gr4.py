"""GR4: two-pass goal labeler (gr3/twopass.py) on the hardq reader, in two stages around gr3/dense.py renders.

--stage 1 trains hardq exactly as gr3/run.py (train starts of --frames), saves the LoRA adapter to OUT/adapter, and on
every rollout of --dense (dense.py --steps coarse) reads:
  hardq    the per-frame reader on the full frames at the success step s and at s - 1 (GR3's transition metric)
  pass1    one switch over the full frames at the coarse steps: t1
and writes OUT/stage1.json (per rollout). --crops (GR4a) trains on each frame's goal-object crop instead of the full
frame with probability 1/2 (gr3/frames.py --crop output as --frames; as run.py --codec).
--stage 2 loads FROM/adapter and FROM/stage1.json (a stage-1 OUT) and, on every rollout of --dense (dense.py --steps WINDOWS) with a t1, reads
  full     pass 2 on the full frame of every step of the window around t1
  crop     pass 2 on the goal-object crop of every step of the window
and writes OUT/gr4.json: per set (tails; rollouts that stop at success, where the last step is s, so no call can be
late and calling the last step ("end") is always exact) the calls exact / within 1, 2 / early / late
(never included) / never, and frame BA on the window steps (the pass-2 calls vs hardq's per-frame answers there), and
OUT/rows.json (per rollout).
--stage 3 loads FROM/adapter and writes OUT/qmargins.json: the margin of every question on every frame of --dense
(full, and crop where rendered), for gr3/perq.py (per-question switches, on CPU).

    python scripts/gr3/gr4.py --stage 1 --frames FRAMES --dense COARSE --out OUT --steps 1500 --bs 4 --accum 4 \
        --lr 2e-5 --seed 0 [--crops]
    python scripts/gr3/gr4.py --stage 2 --from STAGE1_OUT --dense WINDOWS --out OUT --bs 4
    python scripts/gr3/gr4.py --stage 3 --from STAGE1_OUT --dense DIR --out OUT --bs 4
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gr3 import data, metrics, reader, twopass
from gr3.run import batches


def load(f):
    z = np.load(f, allow_pickle=True)
    task = int(z["task"])
    qs, y = data.units(task, [str(p) for p in z["predicates"]], z["pred_all"])  # [U], bool [T + 1, U]
    return {"name": f.stem, "task": task, "tail": bool(z["tail"]), "qs": qs, "y": y.all(1),
            "at": {int(t): i for i, t in enumerate(z["steps"])}, "full": z["full"], "crop": z["crop"]}


def qread(model, proc, yn, r, kind, steps, dev, bs):
    """Question margins [len(steps), U] of the reader on each step's frame."""
    ims = [Image.open(io.BytesIO(r[kind][r["at"][int(t)]])).convert("RGB") for t in steps]
    m = reader.margins(model, proc, yn, [[im] for im in ims for _ in r["qs"]], [q for _ in ims for q in r["qs"]],
                       dev, bs)
    return m.reshape(len(steps), len(r["qs"]))


def read(model, proc, yn, r, kind, steps, dev, bs):
    """Task margins [len(steps)]: min over the rollout's questions."""
    return twopass.task_margin(qread(model, proc, yn, r, kind, steps, dev, bs))


def dump(model, proc, yn, r, dev, bs):
    """--stage 3: question margins on every rendered frame (full, and crop where rendered)."""
    st = sorted(r["at"])
    return {"steps": st, "y": r["y"][st].tolist(), **{k: qread(model, proc, yn, r, k, st, dev, bs).tolist() for k in ("full", "crop")
                            if len(r[k])}}


def stage1(model, proc, yn, r, dev, bs):
    T, s = len(r["y"]) - 1, twopass.first_true(r["y"])
    hq = read(model, proc, yn, r, "full", [s - 1, s], dev, bs) > 0
    c = twopass.coarse(T)
    return {"name": r["name"], "task": r["task"], "tail": r["tail"], "T": T, "s": s, "hq_before": bool(hq[0]),
            "hq_at": bool(hq[1]), "t1": twopass.switch(c, read(model, proc, yn, r, "full", c, dev, bs))}


def stage2(model, proc, yn, row, r, dev, bs):
    out = {**row, "w": [], "y_w": [], "full_w": [], "crop_w": [], "full": None, "crop": None}
    if row["t1"] is None:
        return out
    w = twopass.window(row["t1"], row["T"])
    out |= {"w": w.tolist(), "y_w": r["y"][w].tolist()}
    for kind in ("full", "crop"):
        m = read(model, proc, yn, r, kind, w, dev, bs)
        out[f"{kind}_w"], out[kind] = m.tolist(), twopass.switch(w, m)
    return out


def windows(rows):
    """Stage-1 rows of one or more seeds -> {rollout: steps} for dense.py --steps (union over seeds)."""
    out = {}
    for row in rows:
        if row["t1"] is not None:
            out.setdefault(row["name"], set()).update(twopass.window(row["t1"], row["T"]).tolist())
    return {k: sorted(v) for k, v in out.items()}


def summarize(rows):
    s = [r["s"] for r in rows]
    hq_ok = sum(r["hq_at"] and not r["hq_before"] for r in rows)
    out = {"n": len(rows), "hardq": {"both_correct": hq_ok, "early": sum(r["hq_before"] for r in rows),
                                     "late": sum(not r["hq_at"] for r in rows)}}
    out["pass1"] = twopass.calls(s, [r["t1"] for r in rows])
    out["end"] = twopass.calls(s, [r["T"] for r in rows])  # call the last step: exact on every stop-at-success rollout
    y = np.concatenate([r["y_w"] for r in rows]).astype(bool)
    raw = np.concatenate([np.array(r["full_w"]) > 0 for r in rows])
    out["hardq"]["window_ba"] = metrics.ba(y, raw)
    for kind in ("full", "crop"):
        out[kind] = twopass.calls(s, [r[kind] for r in rows])
        on = np.concatenate([np.array(r["w"]) >= r[kind] if r[kind] is not None else np.zeros(len(r["w"]), bool)
                             for r in rows])
        out[kind]["window_ba"] = metrics.ba(y, on)
    out["window_frames"] = int(len(y))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    for k in ("--dense", "--out"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--frames", type=Path)
    ap.add_argument("--from", dest="src", type=Path, help="stage 2: the stage-1 output folder")
    for k in ("--steps", "--accum", "--seed"):
        ap.add_argument(k, type=int)
    ap.add_argument("--bs", type=int, required=True)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--crops", action="store_true", help="stage 1: train on crops half the time (--frames from frames.py --crop)")
    ap.add_argument("--limit", type=int, help="smoke test: first N training rollouts and N dense rollouts")
    a = ap.parse_args()
    train = (a.frames, a.steps, a.accum, a.seed, a.lr)
    if (a.stage == 1) != all(x is not None for x in train) or a.stage > 1 and any(x is not None for x in train):
        ap.error("--frames --steps --accum --seed --lr go with --stage 1, and only with it")
    if a.crops and a.stage > 1:
        ap.error("--crops goes with --stage 1")
    if (a.stage > 1) != (a.src is not None):
        ap.error("--from goes with --stage 2 and 3, and only with them")
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    files = sorted(a.dense.glob("*.npz"))[:a.limit]
    if a.stage == 1:
        rng = np.random.default_rng(a.seed)
        torch.manual_seed(a.seed)
        tr = [r for r in data.load_dir(a.frames) if r.split == "train"][:a.limit]
        crops = {r.name: np.load(a.frames / f"{r.name}.npz", allow_pickle=True)["crop"] for r in tr} if a.crops else None
        model, proc, yn = reader.load(dev, lora=True)
        t = time.time()
        losses = reader.train(model, proc, yn, batches(tr, data.examples(tr), "hardq", crops, False,
                                                       a.steps * a.accum, a.bs, rng), dev, a.lr, a.accum)
        model.save_pretrained(a.out / "adapter")
        meta = {"seed": a.seed, "steps": a.steps, "crops": a.crops, "n_train_rollouts": len(tr), "train_s": time.time() - t,
                "loss_last100": float(np.mean(losses[-100:])), "stride": twopass.STRIDE, "half": twopass.HALF}
        rows = [stage1(model, proc, yn, load(f), dev, 2 * a.bs) for f in files]
        (a.out / "stage1.json").write_text(json.dumps({"meta": meta, "rows": rows}))
        print(json.dumps(meta), len(rows), "rollouts;", sum(r["t1"] is None for r in rows), "with no t1")
        return
    from peft import PeftModel
    model, proc, yn = reader.load(dev, lora=False)
    model = PeftModel.from_pretrained(model, a.src / "adapter")
    if a.stage == 3:
        q = {f.stem: dump(model, proc, yn, load(f), dev, 2 * a.bs) for f in files}
        (a.out / "qmargins.json").write_text(json.dumps(q))
        print(len(q), "rollouts")
        return
    s1 = json.loads((a.src / "stage1.json").read_text())
    have = {f.stem: f for f in files}
    rows = []
    for row in s1["rows"][:a.limit]:
        if row["t1"] is not None and row["name"] not in have:
            raise FileNotFoundError(f"{row['name']}: no window frames in {a.dense}")
        rows.append(stage2(model, proc, yn, row, load(have[row["name"]]) if row["t1"] is not None else None, dev,
                           2 * a.bs))
    summ = {**s1["meta"], **{k: summarize([r for r in rows if r["tail"] == tail])
                             for k, tail in (("stop", False), ("tails", True)) if any(r["tail"] == tail for r in rows)}}
    (a.out / "gr4.json").write_text(json.dumps(summ, indent=1))
    (a.out / "rows.json").write_text(json.dumps(rows))
    print(json.dumps({k: v for k, v in summ.items() if k in ("stop", "tails")}, indent=1))


if __name__ == "__main__":
    main()
