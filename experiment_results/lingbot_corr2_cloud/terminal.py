"""Score the frozen Qwen labeler on real LingBot endpoints and prepare blind endpoint review."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_followup import HERE, load_sample
from corr2 import goal, stats, vlm
from corr2.load import frames, upright


def samples(root):
    variants = (HERE.parent / "fastwam_e7_rescue/variants.txt").read_text().split()
    expected = {
        "ood": {f"libero_plus_t{int(v):02d}_i00_s42" for v in variants},
        "idb": {f"libero_10_t{t:02d}_i{i:02d}_s42" for t in range(10) for i in (7, 8)},
    }
    for group, names in expected.items():
        yield group, load_sample(root, group, names)


def endpoint(ep, directory):
    stop = ep.T - 1
    if bool(ep.pred[stop].all()) != ep.success:
        raise ValueError(f"Outcome disagrees with terminal predicates for {ep.stem}")
    with np.load(directory / f"{ep.stem}.npz", allow_pickle=True) as data:
        real, = data["fin_real_jpg"]
        times = data["fin_imag_t"]
        partial = ep.it[-1, -1] < stop
        if partial != bool(len(times)) or partial != ep.meta["dropped_last_chunk"]:
            raise ValueError(f"Inconsistent final chunk for {ep.stem}")
        if partial:
            predicted = data["fin_imag_jpg"]
            if times[0] != ep.it[-1, -1] or times[-1] <= stop:
                raise ValueError(f"Invalid partial timeline for {ep.stem}")
        else:
            times, predicted = ep.it[-1], ep.jpg["imag"][-1]
            if real != ep.jpg["real"][-1, -1]:
                raise ValueError(f"Terminal executed image changed for {ep.stem}")
        if len(predicted) != len(times) or not np.array_equal(times - times[0], ep.meta["imagined"]["offset"]):
            raise ValueError(f"Invalid decoded frame times for {ep.stem}")
        position, = np.flatnonzero(times == stop)
        if not position:
            raise ValueError(f"Terminal frame is only context for {ep.stem}")
        return real, predicted[position], partial


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def measure(root, path):
    ask = vlm.qwen("cuda")
    margins = {}
    for group, (episodes, _) in samples(root):
        batches = defaultdict(list)
        for ep in episodes:
            real, _, _ = endpoint(ep, root / f"{group}_eps")
            margins[ep.stem] = {"sha256": hashlib.sha256(real).hexdigest(), "scores": {}}
            rgb = upright(frames([real], ep.cam), ep.cam)[0]
            for entry, _ in vlm.units(ep):
                batches[entry].append((ep.stem, rgb))
        for entry, batch in batches.items():
            names, images = zip(*batch)
            scores = ask(np.stack(images), entry)
            for stem, score in zip(names, scores, strict=True):
                margins[stem]["scores"][entry[0]] = float(score)
        print(group, len(episodes), "terminal real frames scored")
    write_json(path, {"model": vlm.REPO, "revision": vlm.REV, "episodes": margins})


def diagnostic(pairs):
    predicted, truth = np.asarray(pairs, dtype=bool).T
    result = stats.table(predicted, truth)
    if not truth.any() or truth.all():
        return {**result, "ba": None, "fpr": None, "fpr_gate": None, "ok": False}
    ba, fpr = stats.balanced(predicted, truth)
    enough = (~truth).sum() >= goal.MIN_NEG
    return {**result, "ba": ba, "fpr": fpr,
            "fpr_gate": fpr <= goal.FPR_MAX if enough else "insufficient",
            "ok": ba >= goal.BA_MIN and (not bool(enough) or fpr <= goal.FPR_MAX)}


def audit(episodes, measures, directory, margins):
    original = goal.vlm_gate(episodes, measures)
    terminal, combined = defaultdict(list), defaultdict(list)
    by_episode, new_stops = [], []
    repeated, changed = 0, 0
    for ep in episodes:
        real, _, partial = endpoint(ep, directory)
        row = margins[ep.stem]
        scores = row["scores"]
        if hashlib.sha256(real).hexdigest() != row["sha256"]:
            raise ValueError(f"Terminal frame mismatch for {ep.stem}")
        units = vlm.units(ep)
        if set(scores) != {entry[0] for entry, _ in units} or not np.isfinite(list(scores.values())).all():
            raise ValueError(f"Invalid score set for {ep.stem}")
        measured = measures[ep.stem]
        actual = goal.actual(ep, measured)
        for index, (entry, cols) in enumerate(units):
            q = entry[0]
            labels = measured["g_real"][:, index] > 0
            combined[q].extend(zip(labels, actual[:, index]))
            pair = (scores[q] > 0, ep.pred[-1, cols].all())
            terminal[q].append(pair)
            if partial:
                combined[q].append(pair)
            else:
                repeated += 1
                changed += int(pair[0] != labels[-1])
        outcome = (all(x > 0 for x in scores.values()), ep.success)
        by_episode.append(outcome)
        if partial:
            new_stops.append(outcome)
    per_question = {}
    for q in sorted(terminal):
        updated = diagnostic(combined[q])
        rt = original[q]["rt"]
        per_question[q] = {"terminal": diagnostic(terminal[q]), "augmented_real": updated,
                           "original_real_pass": original[q]["real"]["ok"], "original_rt_pass": rt["ok"],
                           "both_pass": updated["ok"] and rt["ok"]}
    return {"terminal_full_goal": diagnostic(by_episode),
            "omitted_terminal_full_goal": diagnostic(new_stops),
            "overlap_question_checks": repeated, "overlap_label_changes": changed,
            "passed_real": sum(v["augmented_real"]["ok"] for v in per_question.values()),
            "passed_both": [q for q, v in per_question.items() if v["both_pass"]],
            "complete_goals_before_factor_checks": sum(
                all(per_question[entry[0]]["both_pass"] for entry, _ in vlm.units(ep)) for ep in episodes),
            "questions": per_question}


def analyze(root, path, output):
    data = json.loads(path.read_text())
    if (data["model"], data["revision"]) != (vlm.REPO, vlm.REV):
        raise ValueError("Unexpected labeler")
    report = {"model": vlm.REPO, "revision": vlm.REV, "min_ba": goal.BA_MIN,
              "max_fpr": goal.FPR_MAX, "min_negatives": goal.MIN_NEG}
    for group, (episodes, measures) in samples(root):
        report[group] = audit(episodes, measures, root / f"{group}_eps", data["episodes"])
    write_json(output, report)


def review(root, directory):
    """Shuffle sources together. The private key stays outside the reviewer directory."""
    import base64
    import io

    from PIL import Image

    from corr2.manual import PAGE

    items = []
    for group, (episodes, _) in samples(root):
        for ep in episodes:
            real, imagined, _ = endpoint(ep, root / f"{group}_eps")
            earlier = int(np.flatnonzero(ep.it[:, -1] < ep.T - 1)[-1])
            before = int(ep.it[earlier, -1])
            sources = [("terminal", real, ep.T - 1), ("forecast", imagined, ep.T - 1),
                       ("earlier", ep.jpg["real"][earlier, -1], before),
                       ("reconstructed", ep.jpg["rt"][earlier, -1], before)]
            questions = [{"q": q, "answers": [*answers, "Unclear"]} for (q, answers, _), _ in vlm.units(ep)]
            for source, jpeg, step in sources:
                image = upright(frames([jpeg], ep.cam), ep.cam)[0]
                buffer = io.BytesIO()
                Image.fromarray(image).save(buffer, "PNG")
                entry = {"img": base64.b64encode(buffer.getvalue()).decode(), "questions": questions}
                key = {"suite": group, "stem": ep.stem, "source": source, "step": step,
                       "truth": {q: bool(ep.pred[step, cols].all()) for (q, _, _), cols in vlm.units(ep)},
                       "positive": {q: answer for (q, _, answer), _ in vlm.units(ep)}}
                items.append((entry, key))
    np.random.default_rng(20261212).shuffle(items)
    pages = directory / "blind"
    pages.mkdir(parents=True, exist_ok=True)
    template = PAGE.replace("If you cannot tell, pick the answer you find more likely.",
                            "Choose Unclear if the relevant object or relationship is hidden or ambiguous.")
    keys = {}
    for index in range(0, len(items), 46):
        name = f"review_{index // 46 + 1:02d}"
        public = []
        for number, (entry, key) in enumerate(items[index:index + 46], index):
            fid = f"t{number:03d}"
            keys[fid] = key | {"answers": {q["q"]: q["answers"] for q in entry["questions"]}}
            public.append({"id": fid, **entry})
        html = template.replace("manual_labels.json", name + ".json").replace("ITEMS", json.dumps(public))
        (pages / f"{name}.html").write_text(html, encoding="utf-8")
    write_json(directory / "private_key.json", keys)


def score_review(directory, answers):
    keys = json.loads((directory / "private_key.json").read_text())
    labels = {}
    for file in sorted(answers.glob("review_*.json")):
        page = json.loads(file.read_text())
        if labels.keys() & page.keys():
            raise ValueError(f"Repeated response IDs in {file}")
        labels.update(page)
    if labels.keys() != keys.keys():
        raise ValueError("Missing or unexpected frame IDs. Supply one complete review.")
    pairs, unclear = defaultdict(list), defaultdict(int)
    controls = defaultdict(list)
    for fid, key in keys.items():
        response = labels[fid]
        if response.keys() != key["answers"].keys():
            raise ValueError(f"Wrong questions for {fid}")
        if any(value not in key["answers"][q] for q, value in response.items()):
            raise ValueError(f"Invalid answer for {fid}")
        group = key["suite"] + "_" + key["source"]
        if key["source"] != "forecast":
            for q, value in response.items():
                if value != "Unclear":
                    controls[group, q].append((value == key["positive"][q], key["truth"][q]))
        if "Unclear" in response.values():
            unclear[group] += 1
            continue
        predicted = response == key["positive"]
        pairs[group].append((predicted, all(key["truth"].values())))
    report = {}
    for group in sorted(pairs.keys() | unclear.keys()):
        rows = pairs[group]
        report[group] = {"unclear_frames": unclear[group], "answered_frames": len(rows)}
        if group.endswith("_forecast"):
            report[group]["status"] = "Withheld pending independent validation of the reviewers."
        else:
            if rows:
                report[group]["full_goal"] = diagnostic(rows)
            report[group]["by_question"] = {
                q: diagnostic(values) for (source, q), values in controls.items() if source == group
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("measure", "analyze", "review"):
        sub = commands.add_parser(command)
        sub.add_argument("root", type=Path)
        if command != "review":
            sub.add_argument("margins", type=Path)
        if command != "measure":
            sub.add_argument("output", type=Path)
    score = commands.add_parser("score-review")
    score.add_argument("directory", type=Path)
    score.add_argument("answers", type=Path)
    args = parser.parse_args()
    if args.command == "measure":
        measure(args.root, args.margins)
    elif args.command == "analyze":
        analyze(args.root, args.margins, args.output)
    elif args.command == "review":
        review(args.root, args.output)
    else:
        print(json.dumps(score_review(args.directory, args.answers), indent=2, allow_nan=False))
