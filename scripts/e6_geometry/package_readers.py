"""Assemble a private, image-only kit. Keep this archive out of Git and the release folder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

from cohorts import digest, load, require

HERE = Path(__file__).resolve().parent
FILES = (
    "cohorts.py",
    "blind_panel.py",
    "questions.json",
    "targets.py",
    "samples.py",
    "reader.py",
    "decision.py",
    "predict.py",
    "predict_qwen.py",
    "hardq.py",
    "reader-requirements.txt",
)


def instructions(sha):
    return f"""# Private E6 reader kit

Keep the archive and extracted models private. The exact committee and one retrained PR 56 adapter are included. This kit contains no observations. These are diagnostic estimates. Do not treat generated-image calls as validated truth.

From this directory, on Linux with uv and CUDA 12.8, install the reader dependencies. The combined network also runs on CPU. Download the original Qwen base once if you need the hardq comparison. The base path in the saved adapter config is historical. The supplied code uses the local --base argument and checks its file digest.

```bash
uv venv --python 3.11.18 .venv
source .venv/bin/activate
uv pip install -r reader-requirements.txt
sha256sum -c SHA256SUMS
export COMMITMENT={sha}
python predict.py --models models --lock lock.json --commitment "$COMMITMENT" \\
  --task 0 --earlier /data/plus4.png --current /data/plus8.png --device cpu

python -c 'from huggingface_hub import snapshot_download; from hardq import REVISION; snapshot_download("Qwen/Qwen3-VL-2B-Instruct",revision=REVISION,local_dir="qwen",allow_patterns=["*.json","*.txt","model.safetensors"])'
HF_HUB_OFFLINE=1 python predict_qwen.py --models models --lock lock.json --commitment "$COMMITMENT" \\
  --base qwen --task 0 --current /data/plus8.png
```

For the combined reader pass the same camera at commands t−4 and t in upright RGB. The Qwen reader sees only t. Both take the original LIBERO-10 task ID. For imagined video use +4 and +8 from one forecast. Never mix the observed and generated streams. The raw, ending and scheduled calls use different cutoffs. A defer means no automatic decision. The question IDs refer to questions.json.

The gr3 reader comes from the lab's PR 56 at 65ec3e28aedaf8f0347f5ba6017b25c2ca7c8ea7. The pretrained Qwen3-VL-2B-Instruct is distributed by its original authors separately. See the laboratory repository under scripts/e6_geometry for the full protocol.
"""


def package(args):
    path = args.out.resolve()
    require(
        path.suffix == ".zip" and not path.is_relative_to(HERE.parents[1]),
        "Choose a private output ZIP outside this checkout",
    )
    require(digest(args.lock) == args.commitment, "Wrong lock")
    lock = load(args.lock)
    h = lock["hardq"]
    require(h is not None, "Missing retrained Qwen record")
    files = {
        "lock.json": args.lock.read_bytes(),
        "README.md": instructions(args.commitment).encode("utf-8"),
    }
    for name in FILES:
        source = HERE / name
        if name in lock["analysis"]:
            require(digest(source) == lock["analysis"][name], "Locked source changed")
        files[name] = source.read_bytes()
    names = []
    for name, info in sorted(lock["models"].items()):
        if name.split("/")[0] == "matched" and info["arm"] in lock["combine"]:
            require(name == f"matched/{info['arm']}-{int(info['seed'])}", "Bad model ID")
            source = args.models / name / "reader.pt"
            require(digest(source) == info["weight"], "Reader mismatch")
            files[f"models/{name}/reader.pt"] = source.read_bytes()
            names.append(name)
    require(len(names) == 9, "Incomplete matched ensemble")
    gr = args.gr3 / "scripts" / "gr3" / "reader.py"
    require(digest(gr) == h["source"]["reader.py"], "Incorrect upstream reader")
    files["gr3/__init__.py"] = b""
    files["gr3/reader.py"] = gr.read_bytes()
    adapter = args.models / "hardq0" / "adapter"
    require(digest(adapter / "adapter_model.safetensors") == h["adapter"], "Qwen weights changed")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        files[f"models/hardq0/adapter/{name}"] = (adapter / name).read_bytes()
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["SHA256SUMS"] = "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x", compression=ZIP_STORED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    with ZipFile(path) as z:
        require(set(z.namelist()) == set(files) and z.testzip() is None, "Invalid archive")
        for name, expected in hashes.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == expected, "Archive checksum failure")
    print(json.dumps(dict(sha256=digest(path), committee=len(names), adapter=h["adapter"])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "gr3", "lock", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--commitment", required=True)
    package(cli.parse_args())
