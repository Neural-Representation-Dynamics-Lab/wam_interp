"""Two zips to send back, without weights, environments or raw clips: a small one with everything the analysis reads, and a
large one with every episode's path and the models' own videos."""
import sys
import zipfile
from pathlib import Path

from .common import ROOT, WORK

ZIPS = {
    "e1e3_results.zip": (
        "results/**/*.json", "results/cells/**/*.npz", "results/grasp/**/*.npz", "results/smoke_cells/**/*.npz",
        "results/gate/**/*.npz", "results/**/*.failed", "scenes/success/*.json", "scenes/**/*.jpg", "scenes/**/*.failed",
        "logs/*.log", "*_report.txt"),
    "e1e3_paths.zip": tuple(f"results/{x}/**/*.npz" for x in ("cells_more", "baseline", "competence", "success", "check"))}
MORE = {  # part 7
    "e1e3_part7_results.zip": (
        "results/bright/**/*.json", "results/bright/**/*.failed", "results/check3/bright*.json", "results/check3/bright/**/*",
        "results/part7_*.json", "scenes/views/*", "logs/*bright*.log", "logs/run.log", "logs/machine.log", "logs/gpu.log",
        "logs/tests7*.log", "logs/part7_report.log", "part7_report.txt"),
    "e1e3_part7_paths.zip": ("results/bright/**/*.npz",)}
LOG_LIMIT = 200_000  # characters kept from the end of a long log


def pack(name, patterns):
    """-> one line about the zip, or None if there is nothing to put in."""
    target, count = WORK / name, 0
    part = target.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted({p for pattern in patterns for p in WORK.glob(pattern)}):
            if path.name.startswith(".") or not path.is_file():
                continue
            inside = path.relative_to(WORK).as_posix()
            if path.suffix == ".log" and path.stat().st_size > LOG_LIMIT:
                z.writestr(inside, "[...]\n" + path.read_text(errors="replace")[-LOG_LIMIT:])
            else:
                z.write(path, inside)
            count += 1
        for extra in ("protocol.json", "starts.json", "more.json", "SHA256SUMS"):
            if (Path(ROOT) / extra).exists() and count:
                z.write(Path(ROOT) / extra, f"package/{extra}")
    if not count:
        part.unlink()
        return None
    part.replace(target)
    return f"{target}: {count} files, {target.stat().st_size / 1e6:.1f} MB"


def main():
    for name, patterns in (MORE if sys.argv[1:] == ["more"] else ZIPS).items():
        line = pack(name, patterns)
        if line:
            print(line)


if __name__ == "__main__":
    main()
