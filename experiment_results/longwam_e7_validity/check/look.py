"""Writes the clips the Long-WAM validity runner hands the model as images, to look at them.

Runs the runner with the arguments after the folder, with roundtrip and render as its replacements. At every
fifth call the two clips are saved side by side as <folder>/call<k>.png: nine rows from the current frame down to
step 32, the model's decoded own video on the left and the render on the right.

    python look.py <folder> --bundle ... --arm ood --execute native --seed 44 --task-ids 10 --output-dir ...
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

import e7_longwam_validity as runner
from wam_interp.experiments.future_adapter import FutureAdapter

EVERY = 5
folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
clips = []
from_clip = FutureAdapter.from_clip


def keep(self, request, clip, **options):
    clips.append(clip)
    call, second = divmod(len(clips) - 1, 2)
    if second and call % EVERY == 0:
        strips = [np.concatenate(list(c)) for c in clips[-2:]]
        Image.fromarray(np.concatenate(strips, axis=1)).save(folder / f"call{call}.png")
    return from_clip(self, request, clip, **options)


FutureAdapter.from_clip = keep
sys.argv = [sys.argv[0], *sys.argv[2:], "--replacements", "roundtrip", "render"]
runner.main()
