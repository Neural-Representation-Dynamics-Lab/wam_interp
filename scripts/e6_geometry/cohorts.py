"""Index E6 captures and reject partial or leaking splits before reading any pixels."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

POLICIES = ("fastwam_idm", "openwam", "lingbot_va", "fasterwam", "longwam_idm")
SUITES = ("idb", "ood")
PANELS = {
    "previous": (3, (0, 1, 2)),
    "repeat": (1, (1,)),
    "development": (6, (3,)),
    "replication": (2, (4,)),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    text = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        require(path.read_bytes() == text, f"Conflicting output at {path}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(text)


def split_of(panel, slot):
    if panel == "replication":
        return "test"
    if panel == "development" and slot >= 4:
        return "dev"
    if panel == "prospective":
        return "prospective"
    return "train"


def collect(root, panel, count, reps):
    """Require ID and Plus to share a physical start before considering any model."""
    rows = []
    starts = {}
    for suite in SUITES:
        selection = load(root / (suite + ".json"))
        if panel == "repeat":
            # The original allocator also retained two donor slots per task.
            selection = [s for s in selection if s.get("fresh_target") and s["slot"] == 0]
        require(len(selection) == count * 10, "Unexpected number of starts")
        seen = set()
        for spec in selection:
            t, s = spec["base"], spec["slot"]
            require(t in range(10) and s in range(count) and (t, s) not in seen, "Duplicate or bad slot")
            seen.add((t, s))
            identity = (spec["initial_hash"], spec["init"])
            require(starts.setdefault((t, s), identity) == identity, "Unpaired appearance variants")
            for policy in POLICIES:
                for rep in reps:
                    key = f"{policy}/{suite}/{rep}/t{t:02d}s{s}"
                    folder = root / "runs" / key
                    require((folder / "DONE").is_file(), f"Incomplete case {key}")
                    receipt = load(folder / "check.json")
                    files = receipt["sha256"]
                    for rel, sha in files.items():
                        require(
                            Path(rel).as_posix() == rel
                            and not Path(rel).is_absolute()
                            and ".." not in Path(rel).parts
                            and digest(folder / rel) == sha,
                            f"Digest mismatch {key} {rel}",
                        )
                    [filename] = [k for k in files if k.startswith("episodes/") and k.endswith(".npz")]
                    require(
                        "observed.npz" in files and filename[:-3] + "json" in files, "Incomplete receipt"
                    )
                    meta = load((folder / filename).with_suffix(".json"))
                    require(
                        (
                            meta["base"],
                            meta["slot"],
                            meta["model"],
                            meta["rep"],
                            meta["task_id"],
                            meta["initial_hash"],
                            meta["init_id"],
                        )
                        == (t, s, policy, rep, spec["task_index"], *identity),
                        f"Identity mismatch {key}",
                    )
                    rows.append(
                        dict(
                            panel=panel,
                            case=key,
                            model=policy,
                            suite=suite,
                            task=t,
                            slot=s,
                            split=split_of(panel, s),
                            rep=rep,
                            start=identity[0],
                            init=identity[1],
                            task_index=spec["task_index"],
                            setting=meta["category"],
                            seed=meta["effective_seed"],
                            archive=filename,
                            check=digest(folder / "check.json"),
                        )
                    )
    return rows


def verify(rows):
    starts = defaultdict(set)
    per_role = defaultdict(set)
    unique = set()
    for r in rows:
        identity = (r["panel"], r["case"])
        require(identity not in unique, "Duplicate capture")
        unique.add(identity)
        starts[r["start"]].add((r["panel"], r["task"], r["slot"], r["split"]))
        per_role[(r["task"], r["init"])].add(r["start"])
    require(all(len(v) == 1 for v in starts.values()), "Physical start or task leaked across split")
    require(all(len(v) == 1 for v in per_role.values()), "Inconsistent physical start digest")
    return {
        key: dict(
            episodes=sum(r["split"] == key for r in rows),
            starts=len({r["start"] for r in rows if r["split"] == key}),
        )
        for key in sorted({r["split"] for r in rows})
    }


def index(roots, out, prospective=0):
    panels = dict(PANELS)
    if prospective:
        panels["prospective"] = (prospective, (5,))
    rows = []
    for key, (n, reps) in panels.items():
        rows.extend(collect(Path(roots[key]), key, n, reps))
        print(key, len(rows), flush=True)
    support = verify(rows)
    save(out / "index.json", rows)
    save(out / "support.json", dict(support=support, index=digest(out / "index.json")))
    print(support)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roots", type=Path, help="Private JSON mapping panel name to its capture folder")
    cli.add_argument("out", type=Path)
    cli.add_argument("--prospective", type=int, default=0)
    args = cli.parse_args()
    index(load(args.roots), args.out, args.prospective)
