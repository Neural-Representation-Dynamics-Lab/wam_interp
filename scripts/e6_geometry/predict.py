"""Image-only application of the three-arm combined reader to upright RGB pairs.

The inputs are t-4 and t in simulator command units. For a forecast at +8 those
are the +4 and +8 images from that same forecast. A measured camera at t-4 is
not a substitute for a generated frame when evaluating an imagined trajectory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from cohorts import digest, load, require
from decision import calls, question_calls, conjunction, level
from reader import channels, restore
from samples import HEADS


def upright(array):
    a = np.asarray(array)
    require(
        a.dtype == np.uint8 and a.ndim == 3 and a.shape[-1] == 3 and min(a.shape[:2]) > 0,
        "Expected an upright RGB image with uint8 channels",
    )
    if a.shape[:2] != (128, 128):
        a = np.asarray(Image.fromarray(a).resize((128, 128), Image.Resampling.BICUBIC))
    return a


class GoalReader:
    """Outputs are model estimates, never validated goal labels for an imagined scene."""

    def __init__(self, folder: Path, lock: Path, commitment: str, device="cpu"):
        require(digest(lock) == commitment, "Unexpected reader lock")
        spec = load(lock)
        self.device = device
        require(device in ("cpu", "cuda"), "Choose CPU (float32) or CUDA (bf16)")
        if device == "cuda":
            require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA bf16 required")
        self.groups = []
        for arm in spec["combine"]:
            members = []
            for name, record in sorted(spec["models"].items()):
                if name.split("/")[0] != "matched" or record["arm"] != arm:
                    continue
                expected = f"matched/{arm}-{record['seed']}"
                require(name == expected and arm in ("both", "ordering", "history"), "Invalid reader name")
                path = folder / name / "reader.pt"
                require(digest(path) == record["weight"], f"Unexpected weights in {name}")
                net = restore(path, device)
                require(vars(net.spec) == record["spec"], "Architecture differs from the receipt")
                members.append(net)
            require(len(members) == 3, "Need all three seeds")
            self.groups.append(members)
        require(len(self.groups) == 3, "Need all three groups")
        self.rule = spec["calibration"]["combined"]
        self.questions = spec["questions"]["combined"]
        self.commitment = commitment

    @torch.inference_mode()
    def margins(self, frames, heads):
        """Batch form. No goal truth, command index, action or simulator state is accepted."""
        require(
            frames.dtype == np.uint8
            and frames.shape == (len(frames), 2, 128, 128, 3)
            and 0 < len(frames) <= 128,
            "Invalid image batch",
        )
        require(
            heads.shape == (len(frames), 2)
            and np.issubdtype(heads.dtype, np.integer)
            and ((heads >= 0) & (heads < 17)).all(),
            "Invalid questions",
        )
        rgb = torch.as_tensor(np.ascontiguousarray(frames), device=self.device)
        ids = torch.as_tensor(heads, device=self.device, dtype=torch.long)
        scores = []
        for group in self.groups:
            values = []
            for net in group:
                x = channels(rgb, net.spec.history)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    s = net(x, ids)["score"]
                values.append(s.cpu().numpy().astype(float))
            scores.append(np.mean(values, axis=0))
        out = np.mean(scores, axis=0)
        require(np.isfinite(out).all(), "Invalid predictions")
        return out

    def read(self, task, earlier, current):
        require(type(task) is int and task in range(10), "Expected a LIBERO-10 base task ID")
        q = HEADS[task]
        heads = np.asarray([list(q) + [0] * (2 - len(q))])
        active = np.array([[True, len(q) == 2]])
        frames = np.stack((upright(earlier), upright(current)))[None]
        score = self.margins(frames, heads)
        whole = level(score, active)
        unit = question_calls(score, heads, self.questions)
        names = {-1: "defer", 0: "no", 1: "yes"}
        return dict(
            task=task,
            question_ids=list(q),
            raw_margins=score[active].tolist(),
            raw_completion=names[int(calls(whole, (0.0, 0.0))[0])],
            transition_screen=names[int(calls(whole, self.rule["reject"])[0])],
            scheduled_requirements=[names[int(x)] for x in unit[active]],
            scheduled_screen=names[int(conjunction(unit, active)[0])],
            lock=self.commitment,
            device=self.device,
            validated_imagined_label=False,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("models", "lock", "earlier", "current"):
        p.add_argument("--" + f, type=Path, required=True)
    p.add_argument("--commitment", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--task", type=int, required=True)
    args = p.parse_args()
    images = []
    for path in (args.earlier, args.current):
        with Image.open(path) as img:
            images.append(np.asarray(img.convert("RGB")))
    print(
        json.dumps(
            GoalReader(args.models, args.lock, args.commitment, args.device).read(args.task, *images),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
