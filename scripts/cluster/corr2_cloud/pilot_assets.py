"""Stage only the pinned LIBERO assets for the one-task E6 pilot. Run in the measurement environment."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from wam_interp.models.longwam.loader import BASE_ASSETS

BUNDLES = {
    "openwam": ("OpenWAM/OpenWAM-Alpha-Sim-LIBERO", "110b07e4d5581c81520a77419cbb0e9371df231b", None),
    "longwam_idm": ("Efficient-Large-Model/Long-WAM-LIBERO-IDM", "eca2710140fc0d03a2b0259db1d49d5ca60d5122",
                    ["config.yaml", "dataset_stats.json", "model.pt"]),
    "fastwam_idm": ("yuanty/fastwam", "8eaceeb24c3cc92ff2a9c9a9d266a4941b836705",
                    ["libero_optional_idm_2cam224.pt", "libero_optional_idm_2cam224_dataset_stats.json"]),
    "fasterwam": ("hustvl/FasterWAM", "6bf9471ced6919a15ab8fded89f7772f5060c44b",
                  ["libero/step_021700.pt", "libero/dataset_stats.json"]),
}


def fetch(repo, rev, files, dest):
    for attempt in range(3):
        try:
            snapshot_download(repo, revision=rev, allow_patterns=files, local_dir=dest, max_workers=3)
            print(repo, rev, flush=True)
            return
        except OSError:
            if attempt == 2:
                raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    for name, bundle in BUNDLES.items():
        fetch(*bundle, args.directory / name)
    for repo, spec in BASE_ASSETS.items():
        fetch(repo, spec["revision"], list(spec["files"]), args.directory / "wan_assets" / repo)
