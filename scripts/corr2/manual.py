"""G-manual (A5): 120 chunk-end frames, imagined or round-trip (source hidden), labeled blind; kappa vs the VLM.

The page carries only anonymous ids, frames and questions: no real frames, outcomes, sources, tasks or VLM labels.
"""
import base64
import io
import json

import numpy as np
from PIL import Image

from . import stats
from .load import frames, upright
from .vlm import units

N_FRAMES, SEED, KAPPA_MIN = 120, 20261205, 0.6


def pick(eps, ms):
    """Stratify by (suite, source, VLM all-units label) with equal quotas, round-robin over tasks in a stratum."""
    rng = np.random.default_rng(SEED)
    cands = {}
    for e in eps:
        for src in ("imag", "rt"):
            lab = (ms[e.stem][f"g_{src}"] > 0).all(1)  # [C]
            for c in range(len(e.t0)):
                cands.setdefault((e.suite, src, bool(lab[c])), []).append((e, c))
    quota = N_FRAMES // (4 * len({e.suite for e in eps}))
    picks, strata = [], {}
    for key in sorted(cands):
        by_task = {}
        for i in rng.permutation(len(cands[key])):
            e, c = cands[key][i]
            by_task.setdefault(e.task, []).append((e, c))
        groups = [by_task[t] for t in sorted(by_task)]
        order = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
        picks += [(key[1], e, c) for e, c in order[:quota]]
        strata["|".join(map(str, key))] = min(quota, len(order))
    return [picks[i] for i in rng.permutation(len(picks))], strata


def build(eps, ms):
    """Returns (html, key). key maps each frame id to its source and the VLM label per question."""
    picks, strata = pick(eps, ms)
    items, key = [], {"strata": strata, "frames": {}}
    for i, (src, e, c) in enumerate(picks):
        fid = f"f{i:03d}"
        png = io.BytesIO()
        Image.fromarray(upright(frames([e.jpg[src][c, -1]], e.cam)[0], e.cam)).save(png, "PNG")  # shown upright
        us = units(e)
        items.append({"id": fid, "img": base64.b64encode(png.getvalue()).decode(),
                      "questions": [{"q": entry[0], "answers": list(entry[1])} for entry, _ in us]})
        key["frames"][fid] = {"suite": e.suite, "stem": e.stem, "chunk": c, "source": src,
                              "units": [{"q": entry[0], "positive": entry[2],
                                         "vlm": bool(ms[e.stem][f"g_{src}"][c, u] > 0)} for u, (entry, _) in enumerate(us)]}
    return PAGE.replace("ITEMS", json.dumps(items).replace("<", "\\u003c")), key


def score(key, labels, keep):
    """Per suite and source: kappa of manual vs VLM labels on kept types. Gate: imagined kappa >= KAPPA_MIN."""
    pairs = {}
    for fid, f in key["frames"].items():
        for u in f["units"]:
            if u["q"] in keep[f["stem"]]:
                pairs.setdefault(f["suite"], {}).setdefault(f["source"], []).append(
                    (labels[fid][u["q"]] == u["positive"], u["vlm"]))
    out = {}
    for suite, by in pairs.items():
        out[suite] = {src: stats.table(*zip(*p)) for src, p in by.items()}
        k = out[suite]["imag"]["kappa"]
        out[suite]["pass"] = k is not None and k >= KAPPA_MIN
    return out


PAGE = """<!doctype html><meta charset="utf-8"><title>Frame labels</title>
<style>body{font:15px system-ui;max-width:900px;margin:24px auto;padding:0 12px}
.item{border-top:1px solid #999;padding:12px 0}img{width:384px;image-rendering:pixelated}
button{margin:4px;padding:6px 14px}button.on{background:#333;color:#fff}</style>
<h1>Label each frame</h1>
<p>Answer every question from the picture alone. If you cannot tell, pick the answer you find more likely.</p>
<div id="list"></div><button id="save">Download labels</button><span id="left"></span>
<script>
const items=ITEMS, labels={};
const list=document.getElementById('list');
function left(){const n=items.reduce((s,it)=>s+it.questions.filter(q=>!(labels[it.id]||{})[q.q]).length,0);
document.getElementById('left').textContent=` ${n} answers left`;return n;}
for(const it of items){const d=document.createElement('div');d.className='item';
d.innerHTML=`<b>${it.id}</b><br><img src="data:image/png;base64,${it.img}">`;
for(const q of it.questions){const p=document.createElement('p');p.textContent=q.q+' ';
for(const a of q.answers){const b=document.createElement('button');b.textContent=a;
b.onclick=()=>{(labels[it.id]=labels[it.id]||{})[q.q]=a;
for(const x of p.querySelectorAll('button'))x.className=x===b?'on':'';left();};p.appendChild(b);}
d.appendChild(p);}list.appendChild(d);}
document.getElementById('save').onclick=()=>{if(left()){alert('Answer every question first.');return;}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(labels,null,1)],{type:'application/json'}));
a.download='manual_labels.json';a.click();};left();
</script>"""
