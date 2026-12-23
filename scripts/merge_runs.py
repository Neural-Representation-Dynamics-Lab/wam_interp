"""Merge runs split with --tasks (lb_scripted.py, tm_scripted.py, sem1_scripted_edits.py) into one rows.json for the
readers. Each base task's rows must come from one run only.

  python scripts/merge_runs.py OUT RUN_DIR [RUN_DIR ...]   (rows ordered as E7: task, then start; unit folders symlinked)
"""
import json
import sys
from pathlib import Path

out, runs = Path(sys.argv[1]), [Path(p).resolve() for p in sys.argv[2:]]
merged, owner = None, {}
for run in runs:
    report = json.loads((run / "rows.json").read_text())
    if not report["completed"]:
        raise SystemExit(f"{run} did not complete")
    for row in report["rows"]:
        task = row["base_task"]
        if owner.setdefault(task, run) != run:
            raise SystemExit(f"task {task} in both {owner[task]} and {run.name}")
        if (run / row["unit"]).exists():
            row["_src"] = str(run / row["unit"])
    if merged is None:
        merged = {k: v for k, v in report.items() if k != "rows"} | {"rows": []}
    merged["rows"] += report["rows"]
key = lambda r: (r["base_task"], int(r["unit"].rsplit("state", 1)[1]))
merged["rows"].sort(key=key)
merged["merged_from"] = sorted(r.name for r in runs)
out.mkdir(parents=True, exist_ok=True)
for row in merged["rows"]:
    src = row.pop("_src", None)
    if src:
        (out / row["unit"]).symlink_to(src)  # fails if OUT already has this unit
(out / "rows.json").write_text(json.dumps(merged, indent=1))
used = sum("seeds" in r for r in merged["rows"])
print(f"{len(merged['rows'])} rows, {used} used, tasks {sorted(owner)} -> {out / 'rows.json'}")
