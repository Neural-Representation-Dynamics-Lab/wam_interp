"""Offline checks for the exploratory input-format experiment."""

from hashlib import sha256

from audit import ROOT, check, read, same

SHAPES = ("8x256", "8x512", "33x256", "33x512")
MODELS = ("rr", "r1")


def results_table(z):
    g = z["official"]["results"]
    s = z["paired"]["results"]
    rows = [
        "| Model | Frames × side | Grade MAE | Equal sources | Success hits | Timeout TN | Early yes | Exact | Final BA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, label in enumerate(("RoboReward", "Reward-R1")):
        for j, shape in enumerate(SHAPES):
            p, n, exact, hit, tn, fp, _ = s["counts"][i][j]
            overall, equal = g["all"]["mean"][i][j], g["equal_source"][i][j]
            rows.append(f"| {label} | {shape.replace('x', ' × ')} | {overall:.4f} | {equal:.4f} "
                        f"| {hit}/{p} | {tn}/{n} | {fp}/{p+n} | {exact}/{p} | {.5*(hit/p+tn/n):.2%} |")
    return "\n".join(rows)


def contrast_table(z):
    g = z["official"]["results"]["paired"]
    changes = [
        ("8 × 256", "8x256"), ("8 × 512", "8x512"),
        ("33 × 256", "33x256"), ("33 × 512", "33x512"),
        ("Double side at 8", "pixels_8"), ("Double side at 33", "pixels_33"),
        ("More frames at 256", "frames_256"), ("More frames at 512", "frames_512"),
        ("Interaction", "interaction"),
    ]

    def interval(data):
        a, b = data["ci95"]
        return f'{data["point"]:+.4f} [{a:+.4f}, {b:+.4f}]'

    rows = ["| Grade error | RoboReward | Reward-R1 | R1 minus RoboReward |",
            "| --- | ---: | ---: | ---: |"]
    for heading, metric in changes:
        rows.append("| " + heading + " | " + " | ".join(
            interval(g[name][metric]) for name in (*MODELS, "gap")) + " |")
    return "\n".join(rows)


def source_table(z):
    weights = z["official"]["results"]
    rows = ["| Frames × side | Arena | OXE | Equal families | Equal sources | Lower / tied / higher | Changed grades at batch 10 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, shape in enumerate(SHAPES):
        def diff(seq):
            return seq[1][i] - seq[0][i]

        sources = weights["sources"]
        delta = [diff(v["total"]) for v in sources.values()]
        lower = sum(d < 0 for d in delta)
        higher = sum(d > 0 for d in delta)
        changes = "—"
        if i < 3:
            tests = z["official"]["profiles"]
            changes = " / ".join(str(tests[m][shape]["batch_check"]["changed"]) for m in MODELS)
        rows.append(f'| {shape.replace("x", " × ")} | {diff(sources["robo_arena"]["mean"]):+.4f} | '
                    f'{diff(weights["oxe"]["mean"]):+.4f} | {diff(weights["equal_family"]):+.4f} | '
                    f'{diff(weights["equal_source"]):+.4f} | {lower} / {delta.count(0)} / {higher} | {changes} |')
    return "\n".join(rows)


def all_tables(z):
    return [results_table(z), contrast_table(z), source_table(z)]


def verify_contrasts(q, rows):
    for m, values in zip((*MODELS, "gap"), [*rows, [y-x for x, y in zip(*rows)]], strict=True):
        a, b, c, d = values
        expected = dict(zip(SHAPES, values, strict=True))
        expected.update(pixels_8=b-a, pixels_33=d-c, frames_256=c-a, frames_512=d-b, interaction=d-c-b+a)
        check(q[m].keys() == expected.keys(), "Missing effect")
        for name, v in expected.items():
            r = q[m][name]
            same(r["point"], v)
            check(0 <= r["valid"] <= 10000, "Bootstrap count")
            if r["valid"] < 9500:
                check(r["ci95"] is None, "Unstable contrast")
            else:
                lo, hi = r["ci95"]
                check(lo <= hi, "Invalid range")


def verify_factor():
    z = read("video-formats")
    check(z["arms"] == list(SHAPES) and z["readers"] == list(MODELS), "Wrong order")
    check(z["draws"] == 10000 and z["seed"] == 19122026, "Sampling protocol")
    check(z["mismatched_headers"] == 502 and z["source_frames"] == 2551, "Container counts")
    for filename in ("factor_stats.py", "factor_video.py"):
        source = (ROOT / filename).read_bytes().replace(b"\r\n", b"\n")
        check(z["seals"][filename] == sha256(source).hexdigest(), "Source changed")

    check(sha256((ROOT/"FORMATS_PLAN.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest() == z["plan"],
          "Plan differs")
    ref = read("reward-benchmark")
    g = z["official"]["results"]
    t = z["paired"]["results"]
    check(g["all"]["n"] == 2831 and g["oxe"]["n"] == 1831, "Incomplete public data")
    check(len(g["sources"]) == 23 and sum(row["n"] for row in g["sources"].values()) == 2831,
          "Source count")
    verify_contrasts(g["paired"], g["all"]["mean"])
    exact, ba = [], []
    for i, (name, old) in enumerate(zip(MODELS, ("sft", "reasoning"), strict=True)):
        orig = read("episodic-sft" if name == "rr" else "episodic")["paired"]
        pairs = t["counts"][i]
        exact.append([x/p for p, n, x, hit, tn, early, skipped in pairs])
        ba.append([.5*(hit/p+tn/n) for p, n, x, hit, tn, early, skipped in pairs])
        for j, shape in enumerate(SHAPES):
            for panel, size in (("official", 2830), ("paired", 1200)):
                profiles = z[panel]["profiles"]
                u = profiles[name][shape]
                check(u["n"] == size == sum(u["histogram"]) and u["n"]-u["histogram"][0] == u["valid"],
                      "Missing grades")
                check(u["strict"] <= u["valid"] and u["pixels"] == profiles["rr"][shape]["pixels"],
                      "Input mismatch")
                if panel == "official" and j != 3:
                    block = u["batch_check"]
                    check(block["n"] == 120 and block["batch"] == 10, "Probe count")
                    mat = block["matrix"]
                    check(sum(map(sum, mat)) == 120 and list(map(sum, zip(*mat))) == block["histogram"],
                          "Inconsistent repeat")
                    check(block["changed"] == 120-sum(row[k] for k, row in enumerate(mat)), "Repeat drift")
                if panel == "paired" and j in (0, 3):
                    check(u["sha256"] == orig["profiles"]["long" if j else "short"]["predictions"],
                          "Stored simulator grades changed")
                if panel == "official" and j == 3:
                    check(u["sha256"] == ref["profiles"][old]["predictions"], "Stored grades changed")

            p, n, x, hit, tn, early, missed = pairs[j]
            check(p == 506 and n == 94 and 0 <= x <= hit <= p and 0 <= tn <= n, "Timing counts")
            check(0 <= early <= p+n and 0 <= missed <= p+n, "Early/missing counts")
            if j in (0, 3):
                base = orig["total"]["methods"][name if j else "small"]
                same(x, base["success"]["correct_both"])
                same(hit, base["end"]["tp"])
                same(tn, base["end"]["tn"])
                same(early, base["early"]["fp"])
            sources = g["sources"]
            means = []
            for key, row in sources.items():
                total = row["total"][i][j]
                check(0 <= row["exact"][i][j] <= row["n"]-row["missing"][i][j], "Invalid grade counts")
                check(abs(row["signed"][i][j]) <= total <= 4*row["n"], "Impossible loss")
                means.append(total/row["n"])
                same(means[-1], row["mean"][i][j])
                if j == 3:
                    same(means[-1], ref["scores"]["sources"][key]["methods"][old]["mae"])
            same(sum(means)/len(means), g["equal_source"][i][j])
            for section in ("all", "oxe"):
                rows = [v for k, v in sources.items() if section == "all" or k != "robo_arena"]
                for key in ("total", "missing", "signed", "exact"):
                    same(sum(r[key][i][j] for r in rows), g[section][key][i][j])
                same(g[section]["mean"][i][j], g[section]["total"][i][j]/g[section]["n"])
    for k in ("starts", "tasks"):
        verify_contrasts(t[k]["exact"], exact)
        verify_contrasts(t[k]["balanced"], ba)
    text = (ROOT / "FORMATS.md").read_text(encoding="utf-8")
    for table in all_tables(z):
        check(text.count(table) == 1, "Input format table drift")
    print("Format study     Checked grade errors, paired timing and crossed comparisons")


if __name__ == "__main__":
    verify_factor()
