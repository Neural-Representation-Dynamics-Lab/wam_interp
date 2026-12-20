"""Apply the locally retrained PR 56 reader to one upright execution or forecast photograph."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cohorts import digest, load, require
from decision import calls, conjunction, level, question_calls
from predict import upright
from samples import HEADS

BASE_WEIGHTS = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"


class HardQReader:
    """Single-image Qwen comparison. Requires the pinned gr3 on PYTHONPATH and CUDA bf16."""

    def __init__(self, models: Path, base: Path, lock: Path, commitment: str):
        from gr3 import reader
        from peft import PeftModel

        require(digest(lock) == commitment, "Unexpected lock")
        spec = load(lock)
        trained = spec["hardq"]
        adapter = models / "hardq0" / "adapter"
        require(
            trained and digest(adapter / "adapter_model.safetensors") == trained["adapter"],
            "Unexpected Qwen adapter",
        )
        require(digest(Path(reader.__file__)) == trained["source"]["reader.py"], "Upstream code changed")
        mapping = Path(__file__).with_name("questions.json")
        require(digest(mapping) == spec["analysis"][mapping.name], "Questions changed")
        self.questions = load(mapping)
        self.rule = spec["calibration"]["hardq"]
        self.limits = spec["questions"]["hardq"]
        self.commitment = commitment
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA bf16 required")
        with (base / "model.safetensors").open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == BASE_WEIGHTS, "Qwen base changed")
        reader.REPO = str(base)
        self.reader = reader
        backbone, self.proc, self.yn = reader.load("cuda", False)
        self.net = PeftModel.from_pretrained(backbone, adapter).eval()

    def read(self, task, current):
        require(type(task) is int and task in range(10), "Expected a LIBERO-10 base task ID")
        q = HEADS[task]
        frame = Image.fromarray(upright(current))
        values = self.reader.margins(
            self.net,
            self.proc,
            self.yn,
            [[frame] for _ in q],
            [self.questions[i] for i in q],
            "cuda",
            len(q),
        )
        scores = np.asarray(values, dtype=float).reshape(1, len(q))
        active = np.ones_like(scores, dtype=bool)
        whole = level(scores, active)
        units = question_calls(scores, np.array([q]), self.limits)
        names = {-1: "defer", 0: "no", 1: "yes"}
        return dict(
            task=task,
            question_ids=list(q),
            raw_margins=scores.ravel().tolist(),
            raw_completion=names[int(calls(whole, (0.0, 0.0))[0])],
            transition_screen=names[int(calls(whole, self.rule["reject"])[0])],
            scheduled_requirements=[names[int(x)] for x in units[active]],
            scheduled_screen=names[int(conjunction(units, active)[0])],
            lock=self.commitment,
            device="cuda",
            validated_imagined_label=False,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "base", "lock", "current"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--commitment", required=True)
    args = parser.parse_args()
    model = HardQReader(args.models, args.base, args.lock, args.commitment)
    with Image.open(args.current) as frame:
        print(
            json.dumps(model.read(args.task, np.asarray(frame.convert("RGB"))), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
