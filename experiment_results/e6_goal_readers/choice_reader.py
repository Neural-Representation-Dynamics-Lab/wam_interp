"""Probe a frozen five-choice robot judge on the same 33 RGB images per query.

Requires an independently obtained non-commercial JevAny-Robotics-4B adapter
and the pinned JevAny package on PYTHONPATH. No service is contacted.
"""
from __future__ import annotations

import os

import numpy as np

from r1_video import check

BASE = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ADAPTER = "SimpleJev/JevAny-Robotics-4B-LoRA"
ADAPTER_REV = "7d02d8f62be529779be0f2f1bb348a2a36636a87"
CODE = "c99c5bd88c471c0c1aa5adebba6646731f0d0b46"
LEVELS = [
    "1 - No success",
    "2 - Minimal progress",
    "3 - Partial completion",
    "4 - Near completion",
    "5 - Perfect completion",
]
ASK = "How much of the task has the robot accomplished in the final state of the video?"


class ArrayClip:
    """Use the released single-video input path with losslessly predecoded RGB."""
    media_types = frozenset({"video"})

    def __init__(self, frames):
        check(frames.dtype == np.uint8 and frames.shape == (33, 512, 512, 3), "Unexpected video")
        self.frames = frames

    def process_media(self, processor, media, text):
        from transformers.video_utils import VideoMetadata

        check(len(media) == 1 and media[0]["type"] == "video", "Expected one video")
        prefix = processor.vision_start_token + processor.video_token + processor.vision_end_token
        info = VideoMetadata(total_num_frames=33, fps=2.0, duration=16.5, height=512, width=512,
                             frames_indices=np.arange(33), video_backend="pyav")
        return processor(text=[prefix + text], videos=[self.frames], video_metadata=[info],
                         do_sample_frames=False, cap_pixels_per_frame=False, return_tensors="pt")


def encode(processor, frames, task):
    from jevany.model import encode_multimodal

    # A uniform placeholder for the training API. The label is removed before scoring.
    row = {"state": "Task: " + task, "media": [{"type": "video", "uri": "memory"}],
           "questions": [{"instr": ASK, "options": LEVELS.copy(), "label": 0}]}
    x = encode_multimodal(processor, row, max_state=16384, max_branch=16384, strict=True,
                          adapter=ArrayClip(frames))
    del x["labels"]
    check(len(x["decide_idx"]) == 1 and len(x["opt_idx"][0]) == 5, "Option mismatch")
    shape = x["mm"]["video_grid_thw"].tolist()
    check(shape == [[17, 32, 32]], f"Unexpected video grid {shape}")
    return x


def load(base_path, adapter_path, setup_only=False):
    import torch

    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    from jevany.checkpoint import Checkpoint, LoadOptions
    from jevany.model import load_preprocessor

    run = Checkpoint(str(adapter_path))
    meta = run.meta
    check(meta.base == BASE and meta.base_revision == REVISION, "Different base model")
    check(meta.multimodal and meta.decision_mode == "pointer", "Expected the multimodal pointer")
    check(meta.head_dim == meta.head_residual_dim == 256 and meta.tokenizer_saved, "Wrong readout")
    if setup_only:
        return load_preprocessor(str(adapter_path), multimodal=True, backbone_adapter="qwen_vl"), None
    opts = LoadOptions(dtype=torch.bfloat16, attn="sdpa", merge=True, merge_bf16=True,
                       temperature=1.0, base_load_path=str(base_path))
    return run.load("cuda", opts)


def predict(net, encoded):
    import torch

    with torch.inference_mode():
        [raw] = net(encoded)
        check(raw.numel() == 5 and torch.isfinite(raw).all().item(), "Invalid logits")
        return raw.float().reshape(5).cpu().tolist()
