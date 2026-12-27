# The code as it ran

This is the package that ran experiment 7 on the GPU node. It contains the stages of all seven experiments. It is kept as it was, so that the results can
be traced, and is not wired into `src/` or the test suite of the repository.

| Path | What |
|---|---|
| `PROTOCOL.md`, `PROTOCOL_3.md`, `PROTOCOL_4.md` | questions, conditions and rules, fixed before the models ran (experiments 1-4, 5-6, 7) |
| `protocol.json`, `starts.json`, `more.json` | the numbers, starts and episodes the code uses |
| `pins.json`, `requirements/` | model files with revision and hash, package versions |
| `run.sh` | set-up and all runs on the node: `setup`, `smoke`, `full`, `more`, `status`, `pack` |
| `tests/` | tests on the simulator, on tiny random models and on made-up results |
| `e1e3/` | the experiments and the analysis |

| Experiment | Module |
|---|---|
| 1 | `e1e3/competence.py` |
| 2 | `e1e3/onechunk.py`, `clips.py` |
| 3 | `e1e3/grasp.py`, `pick_place.py` |
| 4 | `e1e3/success.py` |
| 5 | `e1e3/late.py` |
| 6 | `e1e3/views.py` |
| 7 | `e1e3/parts.py` (episodes), `partchunk.py` (one chunk) |
| Analysis | `e1e3/results.py` (1-4), `moreresults.py` (5, 6), `partsresults.py` (7) |

`sim.py` holds the simulator side, `models.py` puts a video into each of the three models, `closedloop.py` runs the episodes.

Not included: the folder `repo/`, a copy of this repository's `src/` (as `repo/wam_interp`), `configs/` and `scripts/e1_simulator_pairs.py` at commit `10e5131`,
and the file of checksums (`SHA256SUMS`). To run the package again, put both back. `../tables.py` needs neither.
