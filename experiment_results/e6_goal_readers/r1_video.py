"""Score fixed clips with Robotic Reward-R1. Never save free-text model responses.

The input to score() is a batch of (uint8 THWC RGB frames, instruction) tuples.
The caller constructs the prefix and shuffles paired queries. Source images and
reference labels are not part of this module.
"""
from __future__ import annotations

import ast
import hashlib
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL = "pkulium/RoboReward-R1"
REVISION = "f6183d3fb865899539bc6454846c77bdc1eb17b4"
CARD = "cca0bffc399b12e13de6178a239fd71269af7ff1178ebf5256b779b4a1c29432"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def task_template(card):
    """Read only literal strings and the named task field. Do not run card code."""
    data = Path(card).read_bytes()
    check(digest(data) == CARD, "Unexpected model card")
    fn = data.decode("utf-8").split("def build_prompt(task: str) -> str:")[1].split("\nprocessor =")[0]
    tree = ast.parse("def build_prompt(task):" + fn)
    [ret] = tree.body[0].body
    check(isinstance(ret, ast.Return) and isinstance(ret.value, ast.JoinedStr), "Missing prompt")
    fields = []
    for value in ret.value.values:
        if isinstance(value, ast.Constant):
            check(isinstance(value.value, str), "Not a string")
            fields.append(value.value)
        else:
            check(isinstance(value, ast.FormattedValue) and isinstance(value.value, ast.Name)
                  and value.value.id == "task" and value.format_spec is None, "Unexpected template field")
            fields.append("{task}")
    out = "".join(fields)
    check(out.count("{task}") == 1, "Incorrect number of instructions")
    return out


def indices(n, count=33):
    check(n >= 1 and count >= 2, "Empty clip")
    result = np.rint(np.linspace(0, n-1, count)).astype(int)
    check(result[0] == 0 and result[-1] == n-1, "Omitted endpoint")
    return result


def square(frame, size):
    return np.asarray(ImageOps.pad(frame.convert("RGB"), (size, size),
                                   method=Image.Resampling.BICUBIC, color=(127, 127, 127)))


def sample(file, frames):
    """Keep the first and final images of a public video, preserving aspect ratio."""
    import av

    order = indices(frames)
    available = set(order)
    chosen = {}
    with av.open(str(file)) as movie:
        movie.streams.video[0].thread_count = 1
        n = 0
        for n, frame in enumerate(movie.decode(video=0), 1):
            if n-1 in available:
                chosen[n-1] = square(frame.to_image(), 512)
    check(n == frames, "Unexpected length")
    return np.stack([chosen[i] for i in order])


def answer(text):
    """Model-card reader and stricter complete-block sensitivity check."""
    found = re.search(r"<answer>\s*(.*?)\s*(?:</answer>|$)", text, re.DOTALL)
    if found is None:
        return None, None, False
    digit = re.search("[1-5]", found[1])
    if digit is None:
        return None, None, False
    score = int(digit[0])
    strict = (text.count("<answer>") == 1 and text.count("</answer>") == 1
              and re.search(fr"<answer>\s*{score}\s*</answer>\s*$", text) is not None)
    return score, found.start(1) + digit.start(), strict


class Digits:
    def __init__(self, tokenizer):
        import torch

        toks = [tokenizer.encode(str(n), add_special_tokens=False) for n in range(1, 6)]
        check(all(len(r) == 1 for r in toks), "Expected one token per digit")
        self.ids = [r[0] for r in toks]
        self.index = torch.tensor(self.ids, device="cuda")
        self.values = []

    def __call__(self, input_ids, scores):
        self.values.append(scores.index_select(-1, self.index).detach().float())
        return scores

    def results(self, tokenizer, batch, parser=answer):
        import torch

        logits = torch.stack(self.values, dim=1).cpu()
        check(logits.shape[:2] == batch.shape, "Misaligned generation")
        out = []
        for j, row in enumerate(batch.tolist()):
            text = tokenizer.decode(row, skip_special_tokens=True)
            score, index, strict = parser(text)
            point = dict(score=score, strict=strict, logits5=None,
                         tokens=sum(k != tokenizer.pad_token_id for k in row),
                         response=digest(text.encode("utf-8")))
            if score is not None:
                for pos in reversed(range(len(row))):
                    if row[pos] != self.ids[score-1]:
                        continue
                    if tokenizer.decode(row[:pos], skip_special_tokens=True) != text[:index]:
                        continue
                    z = logits[j, pos].tolist()
                    check(all(math.isfinite(a) for a in z) and z[score-1] == max(z), "Wrong score position")
                    point["logits5"] = z
                    break
            out.append(point)
        return out


def load(checkpoint):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cpu = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    cpu.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa", use_kernels=False,
    ).eval()
    check(model.config.model_type == "qwen3_vl", "Unexpected checkpoint architecture")
    check((cpu.image_processor.patch_size, cpu.video_processor.temporal_patch_size) == (16, 2),
          "Unexpected patch size")
    return cpu, model


def inputs(cpu, items, template):
    import torch

    dialogs, videos, meta = [], [], []
    for rgb, instruction in items:
        n, width, height, channels = rgb.shape
        check((n, width) in ((33, 512), (8, 256)) and width == height and channels == 3
              and rgb.dtype == np.uint8, "Unexpected frame grid")
        check(rgb.shape == items[0][0].shape, "Unequal video shapes in batch")
        ix = list(range(n))
        if n % 2:
            ix.append(n-1)
        videos.append(torch.from_numpy(rgb[ix]).permute(0, 3, 1, 2).contiguous())
        meta.append(dict(total_num_frames=n, fps=2., frames_indices=ix))
        dialogs.append([dict(role="user", content=[
            dict(type="video", video="clip.mp4"),
            dict(type="text", text=template.replace("{task}", instruction)),
        ])])
    text = cpu.apply_chat_template(dialogs, tokenize=False, add_generation_prompt=True)
    x = cpu(text=text, videos=videos, video_metadata=meta, padding=True, do_resize=False,
            do_sample_frames=False, return_tensors="pt")
    expected = [(n+1)//2, height//16, width//16]
    check(x.video_grid_thw.tolist() == [expected]*len(items), "Unexpected patch grid")
    return x


def score(cpu, model, items, template, *, parser=answer, cap=2048):
    import torch

    with torch.inference_mode():
        x = inputs(cpu, items, template).to("cuda")
        capture = Digits(cpu.tokenizer)
        n = x.input_ids.shape[1]
        check(n + cap <= 8192, "Longer than reference context budget")
        result = model.generate(**x, do_sample=False, max_new_tokens=cap, use_cache=True,
                                logits_processor=[capture], pad_token_id=cpu.tokenizer.pad_token_id)
        return capture.results(cpu.tokenizer, result[:, n:], parser=parser)


SUPERVISED = "teetone/RoboReward-8B"
SUPERVISED_REVISION = "3a185b4fce2b1253643105be1f234ae618b9732f"
SUPERVISED_CARD = "af487e6ec8cc8d30f07c915879aa2486c69f0c72abab974179270c60d5f30a82"


def supervised_template(card):
    source = Path(card).read_bytes()
    check(digest(source) == SUPERVISED_CARD, "Unexpected supervised checkpoint card")
    text = source.decode("utf-8").split("```text\n")[1].split("```")[0].strip()
    marker = "<INSERT TASK HERE>"
    check(text.count(marker) == 1 and text.endswith(marker), "Unexpected rubric")
    return text.replace(marker, "{task}")


def supervised_answer(text):
    """Use the first ANSWER field. A single bare integer is a separate fallback."""
    tag = re.search(r"\bANSWER\s*:\s*([1-5])(?!\d)", text, re.IGNORECASE)
    found = tag if tag else re.fullmatch(r"\s*([1-5])\s*", text)
    if found is None:
        return None, None, False
    grade = int(found[1])
    strict = re.fullmatch(fr"\s*ANSWER:\s*{grade}\s*", text) is not None
    return grade, found.start(1), strict
