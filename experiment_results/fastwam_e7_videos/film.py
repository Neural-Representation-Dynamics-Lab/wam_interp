"""Roadmap E7: what Fast-WAM imagines at each call, next to the clip arm A gives it at that call.

Runs e7_fastwam_rescue.py with its own arguments and one more, --videos. With --future native the episode is the
normal one and with --future rollout the arm A one. Per episode it writes
- <videos>/<future>/seed<seed>_<variant>.mp4: every call's nine frames, the decoded generated future above the clip
  built from the source rollout, both as the paired agentview and wrist frames the VAE takes;
- .png: the frames at 0, 8, 16, 24 and 32 steps of four calls spread over the episode;
- .json: per call, the mean absolute difference between the two, frame by frame, in uint8 levels.

    python film.py --videos videos --future native --seed 42 --task-ids 207 721 305 --sources ... --output-dir ...
"""

import argparse
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

import e7_fastwam_rescue as rescue
from wam_interp.experiments.futures import capture_future
from wam_interp.experiments.simulator_video import paired_camera_clip

FPS = 6
SHEET_CALLS, SHEET_FRAMES = 4, (0, 2, 4, 6, 8)


def caption(text, width):
    strip = Image.new("RGB", (width, 16))
    ImageDraw.Draw(strip).text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(strip)


def write_video(path, frames):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt, stream.options = "yuv420p", {"crf": "18"}
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())


class FilmingPolicy(rescue.RescuePolicy):
    """The rescue policy, keeping each call's generated future and source clip."""

    folder, calls = None, ()

    def start(self, env, task_id, trial_index):
        super().start(env, task_id, trial_index)
        self.name, self.calls = f"seed{self.base_seed}_{task_id}", []

    def finish(self):
        self.write()
        super().finish()

    def predict_action(self, request):
        result = super().predict_action(request)
        model, source, cameras = self.adapter.model, self.episode.source, self.observation.cameras
        with capture_future(model) as own:  # the generated future again: every run of a call generates the same
            self.adapter.predict_action(request)
        imagined = rescue.decode(model, own["original"])
        rendered = self.episode.scene.render(source.states[result.metadata["rescue"]["source_frames"][1:]],
                                             request.seed % 2**32)
        clip = paired_camera_clip(np.stack([cameras["agentview"]] + [a for a, _ in rendered]),
                                  np.stack([cameras["wrist"]] + [w for _, w in rendered]))
        self.calls.append((imagined, clip))
        return result

    def write(self):
        if not self.calls:
            return
        width = self.calls[0][0].shape[2]
        frames = [np.concatenate([caption(f"call {i}, step +{4 * j}: imagined above, arm A render below", width),
                                  imagined[j], clip[j]])
                  for i, (imagined, clip) in enumerate(self.calls) for j in range(len(clip))]
        write_video(self.folder / f"{self.name}.mp4", frames)

        picked = sorted({round(i) for i in np.linspace(0, len(self.calls) - 1, SHEET_CALLS)})
        rows = [np.concatenate([np.concatenate([caption(f"call {i}, step +{4 * j}", width), imagined[j], clip[j]])
                                for j in SHEET_FRAMES], axis=1)
                for i, (imagined, clip) in ((i, self.calls[i]) for i in picked)]
        Image.fromarray(np.concatenate(rows)).save(self.folder / f"{self.name}.png")

        differences = [np.abs(imagined[1:].astype(np.int16) - clip[1:]).mean(axis=(1, 2, 3)).tolist()
                       for imagined, clip in self.calls]
        (self.folder / f"{self.name}.json").write_text(json.dumps(differences) + "\n")
        self.calls = []


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--future", choices=("native", "rollout"), required=True)
    args, rest = parser.parse_known_args()
    FilmingPolicy.folder = args.videos / args.future
    FilmingPolicy.folder.mkdir(parents=True, exist_ok=True)
    rescue.RescuePolicy = FilmingPolicy
    sys.argv[1:] = ["--future", args.future, *rest]
    rescue.main()


if __name__ == "__main__":
    main()
