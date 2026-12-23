"""Read the pinned LIBERO boundary split of WorldFailBench without unpacking paths.

Use a trusted local copy from ACERobotics/WorldFailBench at
ea0776850e3b5322932e4f25c9dae67c300d1075. Requires PyAV, NumPy and Pillow.
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections import Counter, deque
from pathlib import Path

import av
import numpy as np
from PIL import Image

DIGEST = "02a648d37e0a9c0b7999e5ae5ed88a1d7d6ba4160b4e7171b2ddf4da79297346"
TASKS = {2: "KITCHEN_SCENE3_", 3: "KITCHEN_SCENE4_", 5: "STUDY_SCENE1_",
         8: "KITCHEN_SCENE8_", 9: "KITCHEN_SCENE6_"}
START = "dataset/boundary/LIBERO/"


def check(test, msg):
    if not test:
        raise ValueError(msg)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def frames(data):
    with av.open(io.BytesIO(data)) as movie:
        s = movie.streams.video[0]
        check((s.width, s.height, s.average_rate) == (256, 256, 20), "Unexpected video format")
        s.thread_count = 1
        last = deque(maxlen=9)
        n = 0
        for n, frame in enumerate(movie.decode(video=0), start=1):
            if n == 1:
                anchor = frame
            last.append(frame)
        check(n > 0, "Missing video")
        keep = [anchor, last[0], last[-min(len(last), 5)], last[-1]]
        sample = np.stack([np.asarray(frame.to_image().convert("RGB").resize(
            (128, 128), Image.Resampling.BICUBIC)) for frame in keep])
    return n, sample


def records(filename):
    """Return an opaque video index, its images and a separate outcome table."""
    digest = hashlib.sha256()
    with Path(filename).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    check(digest.hexdigest() == DIGEST, "Unexpected archive")
    metadata, labels, pixels = {}, {}, {}
    with tarfile.open(filename, "r|gz") as tape:
        for m in tape:
            if not m.isfile() or not m.name.startswith(START):
                continue
            k, _, name = m.name[len(START):].rpartition("/")
            check(m.size < 32 * 1024**2, "Unexpected file size")
            data = tape.extractfile(m).read()
            if name == "rollout.mp4":
                length, sample = frames(data)
                pixels[k] = (sha(data), length, sample)
            elif name == "scene.json":
                labels[k] = json.loads(data)
            elif name == "metadata.json":
                metadata[k] = json.loads(data)
    check(len(metadata) == 60 and len(labels) == 1200 and pixels.keys() == labels.keys(), "Incomplete cohort")
    order = sorted(labels, key=lambda k: sha(("eval-17|" + k).encode()))
    sides, positive, starts = Counter(), Counter(), set()
    inputs, truth = [], []
    for k in order:
        pair, side, _ = k.rsplit("/", 2)
        item, desc = labels[k], metadata[pair]
        task, dim = desc["task_id"], desc["dimension"]
        starts.add((task, desc["base_episode"]))
        check(side in ("success", "failure") and type(item["success"]) is bool, "Bad outcome")
        check(item["task"].startswith(TASKS[task]), "Unrecognized task")
        check(item["policy"] == "pi05_head_finetuned", "Different policy")
        check(pair.startswith(dim + "/"), "Dimension mismatch")
        target = int(item["success"])
        sides[pair, side] += 1
        positive[pair, side] += target
        video, length, a = pixels[k]
        inputs.append(a)
        truth.append(dict(code=sha(("eval-17|" + k).encode()), task=task, pair=pair, side=side,
                          dimension=dim, label=target, video=video, length=length,
                          last=sha(memoryview(a[-1])), stream=sha(memoryview(a))))
    check(len(starts) == 5 and len(sides) == 120, "Start or pair mismatch")
    for (pair, side), count in sides.items():
        check(count == 10, "Missing episode")
        check(positive[pair, side] == metadata[pair][side + "_count"], "Outcome checksum mismatch")
    return np.stack(inputs), truth


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    q = parser.parse_args()
    images, truth = records(q.archive)
    print("Episodes", len(truth), "input digest", sha(memoryview(images)))
    print("Task counts", sorted(Counter(r["task"] for r in truth).items()))
    print("Distinct videos", len({r["video"] for r in truth}))
    print("Simulator successes", sum(r["label"] for r in truth))
