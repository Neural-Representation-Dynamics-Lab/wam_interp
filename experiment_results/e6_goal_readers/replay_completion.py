"""Optional GPU replay of the four goal-completion formats on RoboJudge-Bench."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from replay_robojudge import dialog, manifest, prepare, sequence_hash, templates


def task(instruction, video, explain):
    lead = ("You are given a generated manipulation video in temporal order." if video else
            "The images show the start, middle and end of one generated manipulation video in order.")
    common = (lead + ' The requested task was: "' + instruction + '". Rate the visible goal completion at the end. '
              'A = no completion, B = partial completion, C = full completion, D = impossible to judge. '
              'Consider the intended objects and the required outcome. ')
    if not explain:
        return common + "Respond with exactly one letter (A, B, C or D)."
    return common + (
        'Identify the required final state and the intended object. Compare the initial and final images. '
        'Check whether the result holds at the end or whether the agent is only approaching it. '
        'If multiple changes are required, all must be achieved to give C. Use B for visible but incomplete progress. '
        'Use D if the outcome cannot be seen. Output only a JSON object with two fields, '
        '{"evidence":"one sentence on visible changes and missing conditions","answer":"A or B or C or D"}.'
    )


def trio(filename):
    import av
    from PIL import Image, ImageOps

    with av.open(filename) as v:
        v.streams.video[0].thread_count = 1
        n = v.streams.video[0].frames
        if not n:
            n = sum(1 for _ in v.decode(video=0))
            v.seek(0)
        keep = {0, (n - 1) // 2, n - 1}
        out = []
        seen = 0
        for j, frame in enumerate(v.decode(video=0)):
            seen += 1
            if j in keep:
                image = frame.to_image().convert("RGB")
                out.append(ImageOps.pad(image, (256, 256), Image.Resampling.LANCZOS, color=(127, 127, 127)))
        if len(out) != 3 or seen != n:
            raise ValueError("Unexpected frame count")
    return out


def parse_answer(value):
    try:
        answer = json.loads(value)["answer"].strip().upper()
        if answer in ["A", "B", "C", "D"]:
            return "ABCD".index(answer)
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    return 4  # Invalid format. D (3) means a valid response declining to judge.


def run(p, model, config, batch, video, explain):
    import torch

    requests = []
    for item in batch:
        if video:
            media = [dialog(config, "IA", item)[1]["content"][0]]
        else:
            media = [dict(type="image", image=x) for x in trio(item[0])]
        content = media + [dict(type="text", text=task(item[1], video, explain))]
        requests.append([dict(role="user", content=content)])
    options = dict(enable_thinking=False, add_generation_prompt=True)
    if video:
        from qwen_vl_utils import process_vision_info
        text = p.apply_chat_template(requests, tokenize=False, **options)
        images, movies, params = process_vision_info(
            requests, image_patch_size=p.image_processor.patch_size,
            return_video_kwargs=True, return_video_metadata=True)
        cuts, meta = zip(*movies)
        for d in meta:
            indices = list(map(int, d["frames_indices"]))
            if indices[0] or indices[-1] != int(d["total_num_frames"]) - 1:
                raise ValueError("Lost endpoint")
        inputs = p(text=text, images=images, videos=list(cuts), video_metadata=list(meta),
                   padding=True, return_tensors="pt", **params)
    else:
        inputs = p.apply_chat_template(requests, tokenize=True, return_dict=True,
                                       padding=True, return_tensors="pt", **options)
    inputs = inputs.to("cuda")
    with torch.inference_mode():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=224 if explain else 1)
    if explain:
        answer = p.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return [parse_answer(t) for t in answer]
    choices = [p.tokenizer.encode(k, add_special_tokens=False) for k in "ABCD"]
    if any(len(q) != 1 for q in choices):
        raise ValueError("Expected single-token answers")
    return [choices.index([j]) if [j] in choices else 4 for j in out[:, -1].tolist()]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--inference", type=Path, required=True)
    cli.add_argument("--limit", type=int, default=800)
    q = cli.parse_args()
    if not 1 <= q.limit <= 800:
        cli.error("Choose 1 through 800 videos")
    inputs, _ = prepare(q.benchmark, q.limit)
    truth = [item["goal_completed"] for item in manifest(q.benchmark)[:q.limit]]
    config = templates(q.inference)
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    p = AutoProcessor.from_pretrained(q.model, local_files_only=True)
    p.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        q.model, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", use_kernels=False,
    ).eval()
    summary, checks = {}, {}
    for video in (False, True):
        for explain in (False, True):
            preds = []
            for i in range(0, len(inputs), 16):
                preds.extend(run(p, model, config, inputs[i:i+16], video, explain))
            matrix = [[0] * 5 for _ in range(3)]
            for r, a in zip(truth, preds, strict=True):
                matrix[r][a] += 1
            name = ("video" if video else "three") + ("_evidence" if explain else "_direct")
            summary[name] = matrix
            checks[name] = sequence_hash(preds)
    print(json.dumps({"requested": q.limit, "responses": summary, "sequence_checks": checks}, indent=2))


if __name__ == "__main__":
    main()
