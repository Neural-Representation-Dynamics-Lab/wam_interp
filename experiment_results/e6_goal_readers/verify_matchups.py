"""Validate same-generator contrasts using public aggregates, without NumPy."""

from hashlib import sha256
import json
from math import comb, isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(good):
    if not good:
        raise ValueError("Unexpected matched preference result")


def audit(q, crossing):
    n = q["contrasts"]
    check(n > 0)
    for key, rows in [("ranking", 3), ("winners", 4)]:
        t = q[key]
        check(len(t) == rows and all(len(row) == 6 - rows for row in t))
        check(all(type(v) is int and v >= 0 for row in t for v in row))
    table, picks = q["ranking"], q["winners"]
    check(sum(map(sum, table)) == n and 0 <= q["same_share"] <= table[1][1])
    credit = []
    for j, m in enumerate((table, list(zip(*table)))):
        check(sum(row[j] for row in picks) == n)
        if crossing:
            check(q["same_share"] == 0)
            # Picking both winners is sufficient, but not necessary, for ranking the shift.
            check(picks[0][j] <= sum(m[2]) and picks[1][j] <= sum(m[0]))
        credit.append((sum(m[2]) + sum(m[1]) / 2) / n)
    credit.append(credit[1] - credit[0])
    check(len(q["credit"]) == 3 and all(isclose(x, y, abs_tol=1e-13)
          for x, y in zip(credit, q["credit"])))


def verify_matchups():
    raw = json.loads((HERE / "numbers/within-generators.json").read_bytes())
    prev = json.loads((HERE / "numbers/preference-transfer.json").read_bytes())
    x = raw["analysis"]
    cats = prev["transfer"]["input_counts"]
    check(raw["decisions"] == prev["protocol"]["sha256"])
    code = (HERE / "preference_match.py").read_bytes().replace(b"\r\n", b"\n")
    check(raw["code"] == sha256(code).hexdigest())
    check(x["input_pairs"] == sum(comb(v, 2) for v in cats.values()) == 2712)
    check(x["draws"] == 10000 and x["seed"] == 19122026)
    for tag in ("all", "reversals"):
        r = x[tag]
        whole, parts = r["overall"], r["category"]
        check(parts.keys() == cats.keys())
        for name, p in parts.items():
            check(p["contrasts"] <= comb(cats[name], 2) * comb(26, 2))
        for q in [whole, *parts.values(), r["unique_command"]]:
            audit(q, tag == "reversals")
        check(r["unique_command"]["contrasts"] < whole["contrasts"])
        for k in ["contrasts", "same_share"]:
            check(whole[k] == sum(q[k] for q in parts.values()))
        for k in ["winners", "ranking"]:
            for i, row in enumerate(whole[k]):
                for j, v in enumerate(row):
                    check(v == sum(q[k][i][j] for q in parts.values()))
                    if tag == "reversals":
                        check(v <= x["all"]["overall"][k][i][j])
        check(len(r["omit_generator"]) == len(r["ci95"]) == 3)
        for i, v in enumerate(r["omit_generator"]):
            lower = -1 if i == 2 else 0
            check(len(v) == 26 and sorted(v) == v and lower <= min(v) <= max(v) <= 1)
            lo, hi = r["ci95"][i]
            check(lower <= lo <= hi <= 1)
    w = x["all"]["overall"]
    print("Generator pairs  %d contrasts, %.4f -> %.4f" %
          (w["contrasts"], w["credit"][0], w["credit"][1]))


if __name__ == "__main__":
    verify_matchups()
