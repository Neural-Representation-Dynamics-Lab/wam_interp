"""Example frames (PNG) and clips (MP4) for goal-reader results: the step before success next to the success step,
each model's call drawn on, and a clip of what the model watched.

    python scripts/gr3/evidence.py bl1 --frames FRAMES --runs BL1_DIR... --out OUT
    python scripts/gr3/evidence.py gr4a --dense WIN --rows ROWS.json --out OUT

bl1: per picked transition, OUT/<name>.png (frame at s-1 | frame at s, truth and each run's call) and OUT/<name>.mp4
(the clip up to s, 4 fps, step shown). gr4a: per picked tail, a 2x2 PNG (full and crop at s-1 and s, each arm's call)
and an MP4 of the window (full | crop, truth and each arm's switch marked). OUT/index.json lists what was picked and why.
"""
import argparse
import io
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gr3 import data
from gr3.baselines import INSTRUCTIONS

PX = 448
POLICY = {"fastwam_idm": "Fast-WAM", "lingbot_va": "LingBot-VA"}
NAME = {"full": "Full-image prediction", "crop": "Cropped-image prediction"}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
GREEN, RED, INK, BG = (0, 105, 45), (190, 20, 20), (20, 20, 20), (255, 255, 255)


def font(px, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, px)


def jpg(b):
    return Image.open(io.BytesIO(b)).convert("RGB")


def card(im, title, lines):
    """Frame at PX with a title above and colored text lines below: lines = [(text, color)]."""
    pad, lh = 12, 34
    out = Image.new("RGB", (PX + 2 * pad, PX + 2 * pad + 40 + lh * len(lines)), BG)
    d = ImageDraw.Draw(out)
    d.text((pad, pad), title, fill=INK, font=font(26, True))
    out.paste(im.resize((PX, PX), Image.Resampling.BICUBIC), (pad, pad + 40))
    for k, (t, c) in enumerate(lines):
        d.text((pad, pad + 48 + PX + lh * k), t, fill=c, font=font(25))
    return out


def heading(text, w):
    """Bold text wrapped to width w, as an image."""
    f, words, lines = font(24, True), text.split(), [""]
    for t in words:
        if f.getlength((lines[-1] + " " + t).strip()) > w - 24:
            lines.append(t)
        else:
            lines[-1] = (lines[-1] + " " + t).strip()
    out = Image.new("RGB", (w, 16 + 32 * len(lines)), BG)
    for k, line in enumerate(lines):
        ImageDraw.Draw(out).text((12, 8 + 32 * k), line, fill=INK, font=f)
    return out


def row(cards, header):
    w = sum(c.width for c in cards)
    head = heading(header, w)
    out = Image.new("RGB", (w, head.height + max(c.height for c in cards)), BG)
    out.paste(head, (0, 0))
    x = 0
    for c in cards:
        out.paste(c, (x, head.height))
        x += c.width
    return out


def grid(rows):
    w = max(r.width for r in rows)
    out = Image.new("RGB", (w, sum(r.height for r in rows)), BG)
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out


def mp4(path, frames, fps):
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=16) as w:
        for f in frames:
            a = np.asarray(f)
            w.append_data(a[: a.shape[0] // 16 * 16, : a.shape[1] // 16 * 16])


def overlay(im, text, color):
    im = im.resize((PX, PX), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(im)
    d.rectangle((0, PX - 44, PX, PX), fill=(255, 255, 255))
    d.text((10, PX - 38), text, fill=color, font=font(24, True))
    return im


def mark(ok):
    return ("\u2713 " if ok else "\u2717 "), (GREEN if ok else RED)


def truth_line(truth):
    return (f"Truth: {'task complete' if truth else 'not complete yet'}", INK)


def call_text(run, clip):
    if run["model"] == "roboreward":
        return f"RoboReward {clip['score']}/5: {'done' if clip['complete'] else 'not done'}"
    return f"Robometer {clip['score']:.2f}: {'done' if clip['complete'] else 'not done'}"


def bl1(a):
    rs = [r for r in data.load_dir(a.frames) if r.split == "test"]
    by_name = {r.name: r for r in rs}
    runs = [json.loads((d / "summary.json").read_text()) | {"rows": {x["name"]: x for x in json.loads(
        (d / "rows.json").read_text())}} for d in a.runs]
    tr = {rs[k].name: (k, at, before) for k, at, before in data.transitions(rs)}
    names = sorted(tr)
    rng = np.random.default_rng(0)
    picks = {n: "random" for n in rng.choice([n for n in names if by_name[n].policy == "fastwam_idm"], 4,
                                             replace=False)}
    picks |= {next(n for n in names if by_name[n].policy == "lingbot_va"): "first LingBot-VA transition"}
    for run in runs:  # one transition each model gets right on both steps, if any
        ok = [n for n in names if run["rows"][n]["at"]["complete"] and not run["rows"][n]["before"]["complete"]]
        if ok:
            picks.setdefault(ok[0], f"{run['model']} right on both steps")
    index = []
    for n, why in picks.items():
        k, at, before = tr[n]
        r = by_name[n]
        cards = []
        for i, truth in ((before, False), (at, True)):
            clip = "at" if truth else "before"
            lines = [truth_line(truth)]
            for run in runs:
                c = run["rows"][n][clip]
                m, col = mark(c["complete"] == truth)
                lines.append((m + call_text(run, c), col))
            cards.append(card(r.image(i), f"step {r.steps[i]} ({'success step' if truth else 'one step before'})",
                              lines))
        row(cards, f"Task: {INSTRUCTIONS[r.task]} (robot policy: {POLICY[r.policy]}). Truth = simulator. RoboReward says done at 5/5, Robometer above 0.5. \u2713/\u2717 = the call is right/wrong.").save(a.out / f"{n}.png")
        mp4(a.out / f"{n}.mp4", [overlay(r.image(i), f"step {r.steps[i]}" + ("  success" if i == at else ""),
                                         GREEN if i == at else INK) for i in range(at + 1)], 4)
        index.append({"name": n, "why": why, "task": INSTRUCTIONS[r.task], "policy": r.policy,
                      "png": f"{n}.png", "mp4": f"{n}.mp4",
                      "calls": {run["model"]: {c: run["rows"][n][c] for c in ("before", "at")} for run in runs}})
    (a.out / "index.json").write_text(json.dumps(index, indent=1))


def gr4a(a):
    rows = [x for x in json.loads(a.rows.read_text()) if x["tail"]]
    ok = [x for x in rows if x["s"] - 1 in x["w"] and x["s"] in x["w"]]

    used = set()

    def first(f):
        return next((x for x in ok if f(x) and x["name"] not in used), None)

    kinds = {"crop prediction exact": lambda x: x["crop"] == x["s"],
             "crop prediction early": lambda x: x["crop"] is not None and x["crop"] < x["s"],
             "crop prediction never fires": lambda x: x["crop"] is None,
             "full-image prediction early": lambda x: x["full"] is not None and x["full"] < x["s"]}
    index = []
    for why, f in kinds.items():
        x = first(f)
        if x is None:
            continue
        used.add(x["name"])
        z = np.load(a.dense / f"{x['name']}.npz", allow_pickle=True)
        pos = {int(s): i for i, s in enumerate(z["steps"])}
        task = int(z["task"])

        def arm(k):
            if x[k] is None:
                return "never predicts success"
            d = x["s"] - x[k]
            return f"first predicts success at step {x[k]}" + (" (exact)" if d == 0 else f" ({abs(d)} step{'s' * (abs(d) > 1)} {'early' if d > 0 else 'late'})")

        rws = []
        for view in ("full", "crop"):
            cards = []
            for s, truth in ((x["s"] - 1, False), (x["s"], True)):
                call = x[view]
                says = call is not None and s >= call
                m, col = mark(says == truth)
                cards.append(card(jpg(z[view][pos[s]]), f"step {s}" + (" (success step)" if truth else " (one step before)"),
                                  [truth_line(truth), (m + f"reader says {'done' if says else 'not done'}", col)]))
            rws.append(row(cards, f"{NAME[view]}: {arm(view)}"))
        grid([heading(f"Task: {INSTRUCTIONS[task]}. Example: {why}. Goal reader hardq (GR4a, seed 0); "
                      "Truth = simulator. \u2713/\u2717 = its call is right/wrong.", rws[0].width)] + rws).save(a.out / f"{x['name']}.png")
        frames = []
        for s in x["w"]:
            col = GREEN if s >= x["s"] else INK
            tags = [t for t, k in (("true success", "s"), ("full predicts", "full"), ("crop predicts", "crop")) if x[k] == s]
            text = f"step {s}" + (f": {', '.join(tags)}" if tags else "")
            f_, c_ = jpg(z["full"][pos[s]]), jpg(z["crop"][pos[s]])
            both = Image.new("RGB", (2 * PX, PX), BG)
            both.paste(overlay(f_, text, col), (0, 0))
            both.paste(overlay(c_, "crop around the goal objects", col), (PX, 0))
            frames.append(both)
        mp4(a.out / f"{x['name']}.mp4", frames, 3)
        index.append({"name": x["name"], "why": why, "task": INSTRUCTIONS[task], "s": x["s"], "full": x["full"],
                      "crop": x["crop"], "t1": x["t1"], "png": f"{x['name']}.png", "mp4": f"{x['name']}.mp4"})
    (a.out / "index.json").write_text(json.dumps(index, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("bl1", "gr4a"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=Path)
    ap.add_argument("--runs", type=Path, nargs="+")
    ap.add_argument("--dense", type=Path)
    ap.add_argument("--rows", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"bl1": bl1, "gr4a": gr4a}[a.kind](a)


if __name__ == "__main__":
    main()
