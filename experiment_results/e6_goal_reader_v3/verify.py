"""Match the README table to numbers/round2.json (standard library only)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROWS = ("zero", "base", "hard", "hardq", "hardq_s1", "hardq_pair", "hard_codec", "latent")


def main():
    n = json.loads((ROOT / "numbers" / "round2.json").read_text())
    text = (ROOT / "README.md").read_text()
    table = [l for l in text.split("\n\n")[3].splitlines()[2:]]
    if len(table) != len(ROWS):
        raise SystemExit(f"expected {len(ROWS)} table rows, found {len(table)}")
    for arm, line in zip(ROWS, table):
        cells = line.strip("|").split("|")[1:]
        got = [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", " ".join(cells))]
        f, e6, c = n[arm]["frame"], n[arm]["frame"]["transition"]["e6"], n[arm]["corr2"]
        want = [e6["correct_both"], e6["both_no"], e6["both_yes"], e6["reversed"], f["ba_all"], c["real"], c["imag"]]
        for g, w in zip(got, want, strict=True):
            if abs(g - w) > 5e-4 + 1e-12:
                raise SystemExit(f"{arm}: table {g} vs record {w}")
        if sum(want[:4]) != e6["eligible"]:
            raise SystemExit(f"{arm}: paired counts do not sum to {e6['eligible']}")
    print(f"ok: {len(ROWS)} rows match numbers/round2.json")


if __name__ == "__main__":
    main()
