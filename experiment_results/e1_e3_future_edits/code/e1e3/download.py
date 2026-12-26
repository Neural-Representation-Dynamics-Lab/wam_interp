"""Downloads the pinned model files and scene assets, and checks every byte.

A file that is already on this machine is linked instead of downloaded again: E1E3_REUSE lists folders to look in
(by default Jiwon's two E7 folders and the Hugging Face cache). Only a file with the same name, size and hash is used.

    python -m e1e3.download [fastwam wan22 ...]
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import ROOT, WORK, write_json

WEIGHTS = WORK / "weights"


def digest(path, expected):
    """sha256 of a file, or its git blob id where Hugging Face lists that (small files)."""
    size = path.stat().st_size
    h = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        while block := f.read(16 << 20):
            h.update(block)
    return h.hexdigest()


def reuse_index():
    """{(name, size): [paths]} of the files in the folders to look in."""
    default = f"{Path.home()}/e7_lingbot_pilot:{Path.home()}/e7_openwam_check:{Path.home()}/.cache/huggingface"
    index = {}
    for folder in filter(None, os.environ.get("E1E3_REUSE", default).split(":")):
        for base, _, names in os.walk(folder, followlinks=False):
            for name in names:
                path = Path(base) / name
                try:
                    index.setdefault((name, path.stat().st_size), []).append(path.resolve())
                except OSError:
                    pass
    return index


def fetch(spec, name, size, expected, index):
    folder = WEIGHTS / spec["folder"]
    target, mark = folder / name, WEIGHTS / ".checked" / spec["folder"] / f"{name}.json"
    if mark.exists() and target.exists() and target.stat().st_size == size:
        if json.loads(mark.read_text())["hash"] == expected:
            return f"ready       {spec['folder']}/{name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    how = None
    if size > 50e6:
        for found in index.get((Path(name).name, size), []):
            if digest(found, expected) == expected:
                target.unlink(missing_ok=True)
                try:
                    os.link(found, target)  # stays even if the other folder is deleted
                except OSError:  # on another disk
                    target.symlink_to(found)
                how = f"linked to {found}"
                break
    if how is None and target.exists() and target.stat().st_size == size and digest(target, expected) == expected:
        how = "already here"
    began = time.time()
    for attempt in range(1, 7):
        if how is not None:
            break
        try:
            if attempt > 2:  # the plain route, in case the fast one stalls
                os.environ["HF_HUB_DISABLE_XET"] = "1"
            from huggingface_hub import hf_hub_download

            if target.is_symlink():
                target.unlink()
            hf_hub_download(spec["repo"], name, repo_type=spec["type"], revision=spec["revision"], local_dir=folder)
            if target.stat().st_size != size or digest(target, expected) != expected:
                target.unlink()
                raise RuntimeError("the downloaded file does not match its pinned size and hash")
            how = f"downloaded in {time.time() - began:.0f} s"
        except Exception as error:
            print(f"attempt {attempt} for {name} failed: {type(error).__name__}: {str(error)[:300]}", flush=True)
            time.sleep(min(60, 5 * attempt))
    if how is None:
        raise RuntimeError(f"could not get {spec['repo']}/{name}")
    write_json(mark, {"hash": expected, "size": size, "how": how, "revision": spec["revision"]})
    return f"ok          {spec['folder']}/{name} ({size / 1e9:.1f} GB, {how})"


def unpack_assets(spec):
    """The LIBERO-Plus scene files go into its checkout; the zip stores them under the authors' own path."""
    root = WORK / "LIBERO-plus" / "libero" / "libero"
    mark = root / "assets" / ".complete"
    archive = WEIGHTS / spec["folder"] / "assets.zip"
    if mark.exists():
        return "ready       LIBERO-Plus assets"
    fetch(spec, *spec["files"][0], {})
    part = root / "assets.part"
    shutil.rmtree(part, ignore_errors=True)
    count = 0
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if "assets/" in member.filename and not member.is_dir():
                member.filename = member.filename[member.filename.index("assets/") + len("assets/"):]
                if member.filename:
                    z.extract(member, part)
                    count += 1
    if count < 500:
        raise RuntimeError(f"Only {count} scene files were in the archive")
    shutil.rmtree(root / "assets", ignore_errors=True)
    part.rename(root / "assets")
    mark.write_text(str(count))
    archive.unlink()
    return f"ok          LIBERO-Plus assets ({count} files)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="*")
    args = parser.parse_args()
    pins = json.loads((ROOT / "pins.json").read_text())["sets"]
    chosen = args.sets or list(pins)
    index = reuse_index()
    work = [(pins[s], *f) for s in chosen if s != "assets" for f in pins[s]["files"]]
    failed = []
    with ThreadPoolExecutor(4) as pool:
        jobs = {pool.submit(fetch, *item, index): item[1] for item in work}
        if "assets" in chosen:
            jobs[pool.submit(unpack_assets, pins["assets"])] = "assets"
        for job, name in jobs.items():
            try:
                print(job.result(), flush=True)
            except Exception as error:
                failed.append(name)
                print(f"FAILED      {name}: {error}", flush=True)
    raise SystemExit(f"{len(failed)} files are missing: {failed}" if failed else 0)


if __name__ == "__main__":
    main()
