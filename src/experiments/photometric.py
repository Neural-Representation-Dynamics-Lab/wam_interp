"""Photometric shifts on raw benchmark cameras, applied before model preprocessing.

These change pixel statistics only. They are not geometry, dynamics, or
object-layout changes. Instruction and robot state are left untouched.
``blur`` and ``haze`` are simple stand-ins for LIBERO-Plus's blur/fog "Noise"
category (uniform haze has no depth dependence); they are not that benchmark.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from wam_interp.types import EnvironmentObservation

# Per-kind parameter at each severity level (index = severity - 1).
# Levels 4-5 are stronger stress settings added for closed-loop robustness tests.
SEVERITIES = {
    "brightness": (0.75, 0.55, 0.35, 0.2, 0.12),        # multiplicative gain (darker)
    "contrast": (0.7, 0.5, 0.3, 0.15, 0.08),            # blend factor toward the per-image mean
    "color_temperature": (0.1, 0.2, 0.35, 0.5, 0.7),    # +warm: R up, B down by this fraction
    "noise": (8.0, 16.0, 32.0, 48.0, 64.0),             # Gaussian std in 0-255 pixel units
    "blur": (1.0, 2.0, 3.5, 5.0, 7.0),                  # Gaussian blur radius in pixels (256 px camera)
    "haze": (0.25, 0.45, 0.65, 0.8, 0.9),               # blend factor toward light gray (200, 200, 200)
}


def perturb_image(image: np.ndarray, kind: str, severity: int, *, seed: int = 0) -> np.ndarray:
    """Return a perturbed copy of an HxWx3 uint8 image."""
    if kind not in SEVERITIES:
        raise ValueError(f"unknown perturbation {kind!r}; choose from {sorted(SEVERITIES)}")
    levels = SEVERITIES[kind]
    if not 1 <= severity <= len(levels):
        raise ValueError(f"severity must be in [1, {len(levels)}], got {severity}")
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8 image, got {image.shape} {image.dtype}")
    value = levels[severity - 1]
    x = image.astype(np.float32)
    if kind == "brightness":
        x = x * value
    elif kind == "contrast":
        x = (x - x.mean()) * value + x.mean()
    elif kind == "color_temperature":
        x = x * np.array([1.0 + value, 1.0, 1.0 - value], dtype=np.float32)
    elif kind == "noise":
        x = x + np.random.default_rng(seed).normal(0.0, value, size=x.shape).astype(np.float32)
    elif kind == "blur":
        from PIL import Image, ImageFilter

        x = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=value)), dtype=np.float32)
    else:
        x = (1.0 - value) * x + value * 200.0
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def perturb_observation(observation: EnvironmentObservation, kind: str, severity: int, *,
                        seed: int = 0) -> EnvironmentObservation:
    """Apply one perturbation to every camera; each camera gets its own noise stream."""
    cameras = {name: perturb_image(image, kind, severity, seed=seed + index)
               for index, (name, image) in enumerate(sorted(observation.cameras.items()))}
    metadata = {**observation.metadata, "perturbation": {"kind": kind, "severity": severity,
                                                        "value": SEVERITIES[kind][severity - 1], "seed": seed}}
    return replace(observation, cameras=cameras, metadata=metadata)
