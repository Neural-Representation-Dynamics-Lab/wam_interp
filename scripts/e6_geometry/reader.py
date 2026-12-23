"""A task-conditioned goal reader. Only RGB history and question IDs enter forward()."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from cohorts import digest, require
from targets import CHANNELS

V23 = "476138c3351890a4930d2ee9566792f020dc6d3a2dbb926671df486470d504b7"
V23_CUTS = (
    1.25,
    2.25,
    1.125,
    3.5,
    2.125,
    2.375,
    1.625,
    -0.25,
    2.875,
    3.125,
    2.875,
    0.5,
    1.0,
    2.375,
    2.375,
    1.125,
    2.0,
)


@dataclass(frozen=True)
class Spec:
    spatial: bool = False
    physical: bool = False
    history: bool = False
    rank: float = 0.0


@dataclass(frozen=True)
class ConstraintSpec(Spec):
    """Restrict the decision to the predicted margins of the task constraints."""

    constrained: bool = True


# Each row lists the constraints for a visual question, in targets.CHANNELS order.
# This is the task definition. It does not depend on an observation or on its truth.
INSIDE = (0, 1, 2, 3)
ON_PLATE = (4, 5, 8)
ON_STOVE = (*INSIDE, 8)
REQUIRED = (
    INSIDE,
    INSIDE,
    INSIDE,
    INSIDE,
    (7,),
    ON_STOVE,
    (6,),
    INSIDE,
    ON_PLATE,
    ON_PLATE,
    INSIDE,
    ON_PLATE,
    INSIDE,
    ON_STOVE,
    (7,),
    INSIDE,
    (6,),
)


def constraint_mask():
    return torch.tensor([[j in row for j in range(len(CHANNELS))] for row in REQUIRED])


ARMS = {
    "rgb": Spec(),
    "physical": Spec(physical=True),
    "crop": Spec(spatial=True),
    "both": Spec(spatial=True, physical=True),
    "ordering": Spec(spatial=True, physical=True, rank=0.35),
    "history": Spec(spatial=True, physical=True, rank=0.35, history=True),
    "history_rgb": Spec(history=True, rank=0.35),
    "direct": ConstraintSpec(spatial=True, physical=True),
    "direct_history": ConstraintSpec(spatial=True, physical=True, history=True, rank=0.35),
}


def conv(a, b, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride=stride, padding=(k - 1) // 2, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(inplace=True),
    )


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(conv(n, n), nn.Conv2d(n, n, 3, padding=1, bias=False), nn.BatchNorm2d(n))
        nn.init.constant_(self.net[-1].weight, 0.25)

    def forward(self, x):
        return F.silu(x + self.net(x))


def coordinates(side):
    grid = (torch.arange(side) + 0.5) / side
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    return torch.stack((x, y), dim=-1)


def gather(x, ids):
    return torch.gather(x, 1, ids.view(*ids.shape, *([1] * (x.ndim - 2))).expand(-1, -1, *x.shape[2:]))


class Visual(nn.Module):
    def __init__(self, spec: Spec):
        super().__init__()
        self.spec = spec
        if isinstance(spec, ConstraintSpec):
            require(spec.physical and spec.constrained, "Missing physical head")
            self.register_buffer("constraints", constraint_mask())
        inputs = 6 if spec.history else 3
        # Compatible with the previous E6 v23 front-camera backbone.
        self.encoder = nn.Sequential(
            conv(inputs, 40, 4, 2),
            conv(40, 80, 3, 2),
            Block(80),
            conv(80, 120, 3, 2),
            Block(120),
            Block(120),
            conv(120, 160, 3, 2),
            Block(160),
            Block(160),
            conv(160, 120, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d(3)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(1080, 17))
        self.maxhead = nn.Linear(120, 17)
        if spec.spatial or spec.physical:
            self.question = nn.Embedding(17, 24)
            self.scene = nn.Sequential(nn.Linear(1080, 160), nn.SiLU())
            width = 184
            if spec.spatial:
                # Separate visual heatmaps for a moved body and its destination.
                self.maps = nn.Sequential(conv(120, 96, 1), nn.Conv2d(96, 34, 1))
                self.register_buffer("xy", coordinates(16).flatten(0, 1))
                self.register_buffer("patch", coordinates(40) - 0.5)
                self.patch_net = nn.Sequential(
                    conv(inputs, 24, 4, 2),
                    conv(24, 48, 3, 2),
                    Block(48),
                    conv(48, 64, 3, 2),
                    Block(64),
                    nn.AdaptiveAvgPool2d(2),
                    nn.Flatten(),
                )
                width += 256 + 4
            self.fuse = nn.Sequential(
                nn.Linear(width, 160), nn.SiLU(), nn.Dropout(0.08), nn.Linear(160, 96), nn.SiLU()
            )
            self.unit = nn.Linear(96, 1)
            if spec.physical:
                self.geometry = nn.Linear(96, len(CHANNELS))

    def initialize(self, weight):
        require(digest(weight) == V23, "Unexpected initial reader")
        state = torch.load(weight, map_location="cpu", weights_only=True)["state"]
        if self.spec.history:
            w = state["encoder.0.0.weight"]
            state["encoder.0.0.weight"] = torch.cat((w, torch.zeros_like(w)), 1)
        missing, unexpected = self.load_state_dict(state, strict=False)
        require(
            not unexpected and not any(k.startswith(("encoder.", "head.", "maxhead.")) for k in missing),
            "Incomplete warm start",
        )

    def local(self, x, feature, ids):
        b = len(x)
        if feature.shape[-2:] != (16, 16):
            feature = F.adaptive_avg_pool2d(feature, (16, 16))
        logits = gather(self.maps(feature).float().view(b, 17, 2, 256), ids)
        center = logits.softmax(-1) @ self.xy
        # One patch per requirement, centered on the predicted interaction.
        # No simulator coordinates or boxes enter this sampling operation.
        point = center.mean(2)
        grid = 2 * (point[:, :, None, None, :] + 0.48 * self.patch) - 1
        crops = F.grid_sample(
            x.float(), grid.view(b, 80, 40, 2), padding_mode="border", align_corners=False
        )
        crops = crops.view(b, x.size(1), 2, 40, 40).transpose(1, 2).reshape(b * 2, x.size(1), 40, 40)
        local = self.patch_net(crops.contiguous(memory_format=torch.channels_last))
        return logits, center, local.reshape(b, 2, -1)

    def forward(self, x, ids):
        h = x
        for i, layer in enumerate(self.encoder):
            h = layer(h)
            if i == 5:
                feature = h
        pooled = self.pool(h)
        base = (self.head(pooled) + self.maxhead(h.amax((-1, -2)))).float()
        out = {"score": gather(base, ids)}
        if self.spec.spatial or self.spec.physical:
            shared = self.scene(pooled.flatten(1))[:, None, :].expand(-1, 2, -1)
            values = [shared, self.question(ids)]
            if self.spec.spatial:
                out["maps"], center, local = self.local(x, feature, ids)
                values.extend([local, center.flatten(2)])
            code = self.fuse(torch.cat(values, -1))
            out["score"] = out["score"] + self.unit(code).squeeze(-1).float()
            if self.spec.physical:
                out["geometry"] = self.geometry(code).float()
                if isinstance(self.spec, ConstraintSpec):
                    # Decisions require every relevant signed prediction to be positive.
                    # No direct RGB logit is added in this arm.
                    active = self.constraints[ids]
                    out["score"] = 8.0 * out["geometry"].masked_fill(~active, torch.inf).amin(-1)
        return out


def channels(pixels, history):
    """[batch, 2, H, W, 3], with observations at t-4 and t."""
    current = pixels[:, 1].float() / 128.0 - 1.0
    if history:
        change = current - (pixels[:, 0].float() / 128.0 - 1.0)
        current = torch.cat((current, change), dim=-1)
    return current.permute(0, 3, 1, 2)


def restore(path, device="cpu"):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    kind = ConstraintSpec if obj["spec"].get("constrained") else Spec
    model = Visual(kind(**obj["spec"]))
    model.load_state_dict(obj["weights"], strict=True)
    return model.eval().requires_grad_(False).to(device=device, memory_format=torch.channels_last)
