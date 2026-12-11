"""Known answers for the CORR2 OOD reader (scripts/corr2_confirm/ood.py) on test_corr2's synthetic captures."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts"), str(ROOT / "scripts/corr2_confirm")]
import ood  # noqa: E402
import posthoc as P  # noqa: E402
from corr2.load import episode  # noqa: E402
from test_corr2 import measured, write  # noqa: E402


def twin(d, src, seed):
    """Another run of src's variant from the same start (same path), saved under another seed's stem."""
    for ext in (".npz", ".json"):
        Path(d / f"{src.stem}{ext}").rename(d / f"{src.stem[:-3]}s{seed}{ext}")
    return episode(d / f"{src.stem[:-3]}s{seed}.npz")


def ood_set(tmp_path, twins):
    """Task 9: variants a, b, c (one start each, different paths); with twins, a second seed of each."""
    eps = []
    for i, v in enumerate("abc"):
        eps.append(write(tmp_path, init=i, suite="libero_plus", variant=f"_{v}", category="Light", C=7, grasp=False))
        if twins:
            (tmp_path / "t").mkdir(exist_ok=True)
            eps.append(twin(tmp_path / "t", write(tmp_path / "t", init=i, suite="libero_plus", variant=f"_{v}",
                                                 category="Light", C=7, grasp=False), 43))
    return eps


def test_all_pool_reproduces_posthoc_c1(tmp_path):
    eps = [write(tmp_path, init=i, C=7, grasp=False) for i in range(3)]
    ms = measured(eps)
    assert ood.c1(eps, ms, "all") | {"pool": None} == P.c1(eps, ms) | {"pool": None}


def test_a_twin_from_the_same_start_is_never_the_lookup(tmp_path):
    """With a second seed of each variant, the all pool finds the twin (lookup error 0, so nothing beats it); the
    other pool looks up other variants only, as without twins."""
    eps = ood_set(tmp_path, twins=True)
    ms = measured(eps)
    assert {e.cluster for e in eps} == {f"{eps[0].cluster[:-2]}_{v}" for v in "abc"} and len(eps) == 6
    assert ood.c1(eps, ms, "all")["nearest"]["value"] == pytest.approx(0, abs=1e-9)
    other = ood.c1(eps, ms, "other")
    assert other["nearest"]["value"] > 0.1
    assert all(o.cluster != e.cluster for e in eps for o in ood.pools(eps, "other")[e.stem])
    (tmp_path / "s").mkdir()
    single = ood_set(tmp_path / "s", twins=False)
    alone = ood.c1(single, measured(single), "other")
    assert other["nearest"]["value"] == pytest.approx(alone["nearest"]["value"], abs=1e-9)


def test_partner_is_one_run_of_the_next_cluster(tmp_path):
    eps = ood_set(tmp_path, twins=True)
    p = ood.pools(eps, "partner")
    cl = sorted({e.cluster for e in eps})
    for e in eps:
        (o,) = p[e.stem]
        assert o.cluster == cl[(cl.index(e.cluster) + 1) % 3]
        assert o.stem == min(x.stem for x in eps if x.cluster == o.cluster)


def test_ood_minus_id_known_answer(tmp_path):
    """Same paths in both sets: 0. Every OOD imagination 3 steps late: the difference is that set's lost margin."""
    (tmp_path / "i").mkdir(), (tmp_path / "o").mkdir(), (tmp_path / "l").mkdir()
    id_ = [write(tmp_path / "i", init=i, C=7, grasp=False) for i in range(3)]
    same = [write(tmp_path / "o", init=i, suite="libero_plus", variant=f"_{v}", category="Light", C=7, grasp=False)
            for i, v in enumerate("abc")]
    r = ood.ood_minus_id(same, measured(same), id_, measured(id_))
    assert r["value"] == pytest.approx(0, abs=1e-9) and r["ood_px"] == pytest.approx(r["id_px"])
    late = [write(tmp_path / "l", init=i, suite="libero_plus", variant=f"_{v}", category="Light", C=7, grasp=False,
                  imag=lambda c, k, s: (0, max(s - 3, 0))) for i, v in enumerate("abc")]
    ms = measured(late)
    eps, per, _ = ood.per_episode(late, ms, ood.pools(late, "partner"))
    want = np.mean(per[:, 3] - per[:, 0]) - r["id_px"]
    r2 = ood.ood_minus_id(late, ms, id_, measured(id_))
    assert r2["value"] == pytest.approx(want) and r2["value"] < -0.1 and r2["ci"][0] <= r2["value"] <= r2["ci"][1]
