"""Checks this machine before the experiments: packages, GPU, and one picture from the simulator's CPU renderer.

    python -m e1e3.check packages requirements/main.txt | render | gpu | code
"""
import hashlib
import importlib.metadata as metadata
import os
import re
import sys
import time

from .common import ROOT, WORK, write_json


def packages(lock):
    """Every pinned package is installed at exactly its pinned version."""
    wrong, count = [], 0
    for line in (ROOT / lock).read_text().splitlines():
        match = re.match(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if not match:
            continue
        name, want = match.groups()
        count += 1
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = "missing"
        if have.split("+")[0] != want.split("+")[0]:
            wrong.append(f"{name}: {have}, wanted {want}")
    if wrong:
        raise SystemExit("Wrong package versions:\n  " + "\n  ".join(wrong))
    print(f"{count} packages at their pinned versions")


def render():
    """A small scene through MuJoCo's OSMesa renderer. Needs no downloads."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><asset><texture name='t' type='2d' builtin='checker' rgb1='.2 .3 .4' rgb2='.8 .7 .6' width='64' "
        "height='64'/><material name='m' texture='t' texrepeat='4 4'/></asset><worldbody><light pos='0 0 3'/>"
        "<geom type='plane' size='2 2 .1' material='m'/><body pos='0 0 .3'><joint type='free'/>"
        "<geom type='sphere' size='.3' rgba='.9 .2 .1 1'/></body></worldbody></mujoco>")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 128, 128) as renderer:
        renderer.update_scene(data)
        image = renderer.render()
    red = (image[..., 0].astype(int) - image[..., 1] > 60).mean()
    if image.std() < 10 or not 0.005 < red < 0.6:
        raise SystemExit(f"The CPU renderer returned a wrong picture (std {image.std():.1f}, red {red:.3f})")
    print(f"CPU renderer works (MUJOCO_GL={os.environ.get('MUJOCO_GL')}, MuJoCo {mujoco.__version__}, "
          f"PyOpenGL {metadata.version('PyOpenGL')}), picture {hashlib.sha256(image.tobytes()).hexdigest()[:12]}")


def gpu():
    import torch

    if os.environ.get("E1E3_TINY"):
        print("rehearsal with tiny models, no GPU")
        return
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU")
    print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH", "not set"))
    torch.manual_seed(0)
    x = torch.randn(1, 8, 5, 64, 64, device="cuda", dtype=torch.bfloat16)
    conv = torch.nn.Conv3d(8, 16, 3, padding=1, device="cuda", dtype=torch.bfloat16)  # the video encoders
    q = torch.randn(1, 4, 256, 64, device="cuda", dtype=torch.bfloat16)
    attend = torch.nn.functional.scaled_dot_product_attention
    with torch.inference_mode():
        same = torch.equal(conv(x), conv(x)) and torch.equal(attend(q, q, q), attend(q, q, q))
        if not same or not torch.isfinite(conv(x).float().sum() + attend(q, q, q).float().sum()):
            raise SystemExit("A small convolution or attention call does not repeat exactly on this GPU")
    info = [f"{torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_memory / 1e9:.0f} GB"
            for i in range(torch.cuda.device_count())]
    for _ in range(6):  # a run that was just stopped may need some seconds to give its memory back
        free = [torch.cuda.mem_get_info(i) for i in range(len(info))]
        full = [i for i, (left, total) in enumerate(free) if left < 0.85 * total]
        if not full:
            break
        time.sleep(5)
    free = [left / 1e9 for left, _ in free]
    write_json(WORK / "results" / "machine.json", {"gpus": info, "torch": torch.__version__, "cuda": torch.version.cuda,
                                                   "cpus": os.cpu_count(), "free_gb": free})
    if full and not os.environ.get("ANYWAY"):
        names = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        busy = "; ".join(f"GPU {names[i] if i < len(names) else i} ({free[i]:.0f} GB free)" for i in full)
        raise SystemExit(f"Something else is using {busy}. Leave it out with GPUS=\"...\", or put ANYWAY=1 in front of "
                         "the command to use it as well")
    print(f"PyTorch {torch.__version__} on {len(info)} GPU(s): {info[0]}, {min(free):.0f} GB free")


def code():
    """The files of this package are the ones that were sent."""
    bad, count = [], 0
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ", 1)
        count += 1
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
            bad.append(name)
    if bad:
        raise SystemExit(f"{len(bad)} files differ from the package that was sent: {bad[:10]}")
    print(f"{count} package files unchanged")


if __name__ == "__main__":
    {"packages": lambda: packages(sys.argv[2]), "render": render, "gpu": gpu, "code": code}[sys.argv[1]]()
