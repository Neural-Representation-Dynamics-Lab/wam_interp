"""Optional GPU replication using local snapshots of the public benchmark and model.

The normal offline audit is verify.py. This script needs the files listed in
METHODS.md and only prints totals. No benchmark images or prompts are vendored.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re

from ordinal import evaluate, expectation, merge, moments

PROMPTS = "1297568c13ec892a7c3ece267384484f350ebdfaee7d8d5dbebfd63642df2d3b"
TEST = "4b9c84cba33b4aa5a9a454277a9e0c82e4ad0db4272f3232b769e2f70381d81d"
PREFIX = "https://huggingface.co/datasets/HuggingFriends/RoboJudge-Bench/resolve/main/"
FIELDS = {"IA": "instruction_alignment", "PA": "physical_adherence"}


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected file revision for {path.name}")
    return data


def templates(path):
    # Read literal strings and numbers only. Do not execute downloaded code.
    wanted = {"IA_SYSTEM_BODY", "IA_PROMPT_BODY", "PA_SYSTEM_BODY", "PA_PROMPT_BODY",
              "VIDEO_FPS", "VIDEO_MAXLEN", "VIDEO_MAX_PIXELS", "VIDEO_MIN_PIXELS"}
    statements = ast.parse(checked(path, PROMPTS)).body
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in statements
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in wanted}
    if set(constants) != wanted:
        raise ValueError("Missing official settings")
    return constants


def manifest(root):
    """Match the frozen interleaved order, including batch boundaries."""
    lines = checked(root / "data/test.jsonl", TEST).decode().splitlines()
    if len(lines) != 800:
        raise ValueError("Expected the full release")
    return sorted(map(json.loads, lines), key=lambda item: hashlib.sha256(
        ("bench-" + item["item_id"]).encode()
    ).hexdigest())


def prepare(root, limit):
    blind, truth = [], []
    for item in manifest(root)[:limit]:
        url = item["video_url"]
        if not url.startswith(PREFIX):
            raise ValueError("Unexpected video path")
        relative = Path(url[len(PREFIX):])
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".mp4":
            raise ValueError("Unsafe path in manifest")
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path.name)
        blind.append((str(path), item["instruction"]))
        truth.append({k: item[f] for k, f in FIELDS.items()})
    return blind, truth


def dialog(config, axis, item):
    path, instruction = item
    video = dict(type="video", video=path, fps=config["VIDEO_FPS"],
                 max_frames=config["VIDEO_MAXLEN"], max_pixels=config["VIDEO_MAX_PIXELS"],
                 min_pixels=config["VIDEO_MIN_PIXELS"])
    prompt = config[axis + "_PROMPT_BODY"]
    if axis == "IA":
        prompt = prompt.format(instruction=instruction)
    return [
        dict(role="system", content=config[axis + "_SYSTEM_BODY"]),
        dict(role="user", content=[video, dict(type="text", text=prompt)]),
    ]


class DigitScores:
    """Record only five values per decoding step, leaving generation unchanged."""

    def __init__(self, tokenizer):
        import torch
        tokens = [tokenizer.encode(str(v), add_special_tokens=False) for v in range(1, 6)]
        if any(len(row) != 1 for row in tokens):
            raise ValueError("The tokenizer does not encode each rating as one token")
        self.ids = [row[0] for row in tokens]
        self.selected = torch.tensor(self.ids, device="cuda")
        self.rows = []

    def __call__(self, input_ids, scores):
        self.rows.append(scores.index_select(-1, self.selected).detach().float())
        return scores


def parse(tokenizer, field, text, sequence, ids, steps):
    """Match the actual rating field, even when earlier prose also contains digits."""
    try:
        value = json.loads(text)[field]
    except (KeyError, TypeError, json.JSONDecodeError):
        return None
    if type(value) is not int or not 1 <= value <= 5:
        return None
    pattern = r'"' + re.escape(field) + r'"\s*:\s*([1-5])(?=\s*[,}])'
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1 or int(matches[0].group(1)) != value:
        return None
    prefix = text[:matches[0].start(1)]
    for pos, token in enumerate(sequence):
        if token == ids[value-1] and tokenizer.decode(sequence[:pos], skip_special_tokens=True) == prefix:
            vector = steps[pos]
            if vector[value-1] != max(vector):
                raise ValueError("Recorded logit did not yield the decoded score")
            return value, expectation(vector)
    return None


def predict(processor, model, messages, axis):
    import torch
    from qwen_vl_utils import process_vision_info
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    images, videos, options = process_vision_info(
        messages, image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True, return_video_metadata=True,
    )
    clips, meta = zip(*videos)
    for info in meta:
        times = list(map(int, info["frames_indices"]))
        if times != sorted(times) or times[0] != 0 or times[-1] != int(info["total_num_frames"]) - 1:
            raise ValueError("Sampler changed or lost an endpoint")
    x = processor(text=prompt, images=images, videos=list(clips), video_metadata=list(meta),
                  padding=True, return_tensors="pt", **options).to("cuda")
    record = DigitScores(processor.tokenizer)
    with torch.inference_mode():
        output = model.generate(**x, do_sample=False, max_new_tokens=1024, logits_processor=[record])
    ids = output[:, x.input_ids.shape[1]:]
    steps = torch.stack(record.rows, 1)
    if steps.shape[:2] != ids.shape:
        raise ValueError("Token scores and generated sequences differ in length")
    texts = processor.batch_decode(ids, skip_special_tokens=True)
    return [parse(processor.tokenizer, FIELDS[axis], text, seq, record.ids, values)
            for text, seq, values in zip(texts, ids.tolist(), steps.tolist(), strict=True)]


def sequence_hash(items):
    """A whole-batch commitment. No videos, instructions or per-clip ratings."""
    data = json.dumps(items, separators=(",", ":"), allow_nan=False).encode("ascii")
    return hashlib.sha256(data).hexdigest()


def summarize(predictions, truth):
    ok = [i for i in range(len(truth)) if all(predictions[a][i] is not None for a in FIELDS)]
    if not ok:
        raise ValueError("No complete clips")
    sums = {a: moments((truth[i][a], *predictions[a][i]) for i in ok) for a in FIELDS}
    scores = {a: evaluate(vals) for a, vals in sums.items()}
    scores["pooled"] = evaluate(merge(sums.values()))
    scores["mean_delta"] = sum(scores[a]["difference"] for a in FIELDS) / 2
    checks = {}
    for axis in FIELDS:
        values = predictions[axis]
        checks[axis] = {
            "greedy": sequence_hash([None if x is None else x[0] for x in values]),
            "expectation": sequence_hash([None if x is None else round(x[1], 8) for x in values]),
        }
    return dict(requested=len(truth), both_valid=len(ok), scores=scores, sequence_checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=800, help="Use 16 for a smoke check")
    args = parser.parse_args()
    if not 1 <= args.limit <= 800:
        parser.error("Choose 1 through 800 videos")
    config = templates(args.inference)
    examples, truth = prepare(args.benchmark, args.limit)
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", use_kernels=False,
    ).eval()
    results = {}
    for axis in FIELDS:
        results[axis] = []
        for start in range(0, len(examples), 16):
            messages = [dialog(config, axis, item) for item in examples[start:start+16]]
            results[axis].extend(predict(processor, model, messages, axis))
            if len(results[axis]) % 80 == 0:
                print(axis, len(results[axis]), "processed", flush=True)
    print(json.dumps(summarize(results, truth), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
