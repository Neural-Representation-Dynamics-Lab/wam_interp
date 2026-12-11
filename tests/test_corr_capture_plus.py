"""CORR2 capture on the real LIBERO-Plus simulator (the OOD job's preflight): variant resolution, ImageMagick, and the
real-env capture checks of test_corr_capture_libero on variant 207 (Background Textures)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

LIBERO = importlib.util.find_spec("libero")  # locates the package without importing it
if LIBERO is None or not any((Path(p) / "libero/benchmark/task_classification.json").is_file()
                             for p in LIBERO.submodule_search_locations):
    pytest.skip("needs the LIBERO-Plus checkout", allow_module_level=True)

import robosuite  # noqa: E402,F401  fails here rather than skipping in test_corr_capture_libero
import torch  # noqa: E402

from test_corr_capture_libero import check_capture, script  # noqa: E402

BASE = "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate"


def variant(task_id):
    config = script.LiberoPlusEvalConfig(task_suite_name=script.SUITE, task_ids=(task_id,), seed=42,
                                         **script.PROTOCOL["lingbot_va"])
    [resolved] = script.tasks(config)
    return resolved


def test_variant_resolves_to_its_bddl_initial_states_and_factor():
    from libero.libero import get_libero_path

    suite, task_id, task, states, category = variant(207)
    assert (suite, task_id, category) == ("libero_plus", 207, "Background Textures")
    assert task.bddl_file == f"{BASE}_table_25.bddl"
    # a background variant starts from the fixed initial states of its base task (libero_10 task 4)
    base = torch.load(Path(get_libero_path("init_states")) / "libero_10" / f"{BASE}.pruned_init", weights_only=False)
    assert np.array_equal(states, base)


def test_imagemagick_motion_blur():
    """LIBERO-Plus imports wand with its envs; Sensor Noise levels 1-10 blur with ImageMagick (MAGICK_HOME)."""
    from PIL import Image
    from libero.libero.envs.env_wrapper import motion_blur

    frame = np.zeros((128, 128, 3), np.uint8)
    frame[60:68, 60:68, 0] = 255  # colour keeps ImageMagick's PNG in RGB; a square, so any blur angle changes it
    # (the angle is np.random.uniform(-45, 45): a full-width stripe came back unchanged at a near-zero angle, job 26054)
    out = motion_blur(Image.fromarray(frame), severity=5)
    assert out.shape == frame.shape and not np.array_equal(out, frame)


def test_real_env_capture_on_a_variant(tmp_path):
    _, task_id, task, states, _ = variant(207)
    check_capture(task_id, task, states[0], tmp_path)
