"""Paired action-chunk deviation metrics. Inputs are [T, D] arrays or tensors."""

from __future__ import annotations

import numpy as np


def _array(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"expected an action chunk [T, D], got shape {array.shape}")
    return array


def _cosine(a: np.ndarray, b: np.ndarray, eps: float) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < eps or nb < eps:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def action_deviation(baseline, candidate, *, prefix_steps: int, eps: float = 1e-6) -> dict:
    """Deviation of ``candidate`` from ``baseline``.

    ``prefix_steps`` is the part of the chunk a closed-loop controller would
    execute before replanning. Cosine values are NaN when a vector norm is
    below ``eps``; ``per_step_cosine_valid`` counts the steps that were defined.
    """
    a, b = _array(baseline), _array(candidate)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if not 0 < prefix_steps <= a.shape[0]:
        raise ValueError(f"prefix_steps must be in [1, {a.shape[0]}], got {prefix_steps}")
    diff = b - a
    step_l2 = np.linalg.norm(diff, axis=1)
    step_cos = np.array([_cosine(x, y, eps) for x, y in zip(a, b)])
    valid = ~np.isnan(step_cos)
    result = {
        "mean_step_l2": float(step_l2.mean()),
        "rms": float(np.sqrt(np.mean(diff ** 2))),
        "max_abs": float(np.abs(diff).max()),
        "first_step_l2": float(step_l2[0]),
        "prefix_mean_step_l2": float(step_l2[:prefix_steps].mean()),
        "chunk_cosine": _cosine(a.ravel(), b.ravel(), eps),
        "per_step_cosine_mean": float(step_cos[valid].mean()) if valid.any() else float("nan"),
        "per_step_cosine_valid": int(valid.sum()),
        "baseline_rms": float(np.sqrt(np.mean(a ** 2))),
    }
    for dim in range(a.shape[1]):
        result[f"dim{dim}_rms"] = float(np.sqrt(np.mean(diff[:, dim] ** 2)))
        result[f"dim{dim}_first_abs"] = float(abs(diff[0, dim]))
    return result


def decoded_deviation(baseline_cmd, candidate_cmd, *, prefix_steps: int) -> dict:
    """Deviation in decoded LIBERO commands over the executed prefix.

    Dims 0-5 are OSC_POSE delta commands (dimensionless controller units in
    [-1, 1]); dim 6 is the binarized gripper (+1 close, -1 open).
    """
    a, b = _array(baseline_cmd)[:prefix_steps], _array(candidate_cmd)[:prefix_steps]
    arm = b[:, :6] - a[:, :6]
    return {
        "cmd_prefix_arm_mean_step_l2": float(np.linalg.norm(arm, axis=1).mean()),
        "cmd_prefix_pos_mean_step_l2": float(np.linalg.norm(arm[:, :3], axis=1).mean()),
        "cmd_prefix_rot_mean_step_l2": float(np.linalg.norm(arm[:, 3:6], axis=1).mean()),
        "cmd_prefix_gripper_flip_rate": float(np.mean(np.sign(a[:, 6]) != np.sign(b[:, 6]))),
    }


def response_shape(alphas, deviations, *, rel_tol: float = 0.02) -> dict:
    """Describe a deviation-vs-alpha curve.

    ``monotonic`` allows dips of ``rel_tol`` times the curve maximum.
    ``midpoint_ratio`` is dev(0.5)/dev(1): 0.5 for a linear response, below
    0.5 when the change arrives late (threshold-like), above when it saturates.
    ``alpha_half`` is the interpolated alpha where the curve first reaches half
    of dev(1).
    """
    x = np.asarray(alphas, dtype=np.float64)
    y = np.asarray(deviations, dtype=np.float64)
    order = np.argsort(x)
    x, y = x[order], y[order]
    top = float(np.max(np.abs(y))) if y.size else 0.0
    steps = np.diff(y)
    monotonic = bool(np.all(steps >= -rel_tol * max(top, 1e-12)))
    end = float(y[-1])
    result = {"monotonic": monotonic, "max_drop": float(-steps.min()) if steps.size else 0.0,
              "dev_at_1": end, "midpoint_ratio": float("nan"), "alpha_half": float("nan")}
    if end > 1e-12:
        if np.any(np.isclose(x, 0.5)):
            result["midpoint_ratio"] = float(y[np.isclose(x, 0.5)][0] / end)
        half = 0.5 * end
        above = np.nonzero(y >= half)[0]
        if above.size:
            i = int(above[0])
            if i == 0:
                result["alpha_half"] = float(x[0])
            else:
                x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
                result["alpha_half"] = float(x0 + (half - y0) * (x1 - x0) / max(y1 - y0, 1e-12))
    return result


def steering(recipient, candidate, target, *, prefix_steps: int, eps: float = 1e-9) -> dict:
    """How far ``candidate`` moved from ``recipient`` toward ``target``.

    ``steer`` is the signed projection <c - r, t - r> / |t - r|^2: 0 = no move,
    1 = fully at the target along that direction, negative = away from it.
    ``closer`` is 1 - |c - t| / |r - t| (1 = reached the target). NaN when the
    target equals the recipient.
    """
    r, c, t = _array(recipient), _array(candidate), _array(target)
    out = {}
    for name, sl in (("", slice(None)), ("prefix_", slice(0, prefix_steps))):
        d = (t[sl] - r[sl]).ravel()
        moved = (c[sl] - r[sl]).ravel()
        denom = float(np.dot(d, d))
        out[f"{name}steer"] = float(np.dot(moved, d) / denom) if denom > eps else float("nan")
        gap = float(np.linalg.norm(d))
        out[f"{name}closer"] = float(1.0 - np.linalg.norm((c[sl] - t[sl]).ravel()) / gap) if gap > eps else float("nan")
    out["target_gap_mean_step_l2"] = float(np.linalg.norm(t - r, axis=1).mean())
    return out
