# The code as it ran

This is the package that ran experiment 9 on the GPU node. It contains the stages of all nine experiments. It is kept as it was, so that the results can
be traced, and is not wired into `src/` or the test suite of the repository. Only `run.sh` differs from the node: the last version there could only start experiment 9, here it
has the earlier commands back.

| Path | What |
|---|---|
| `PROTOCOL.md`, `PROTOCOL_3.md` to `PROTOCOL_7.md` | questions, conditions and rules, fixed before the models ran. The table below says which belongs to which experiment |
| `protocol.json`, `starts.json`, `more.json` | the numbers, starts and episodes the code uses |
| `pins.json`, `requirements/` | model files with revision and hash, package versions |
| `run.sh` | set-up and all runs on the node: `setup`, `smoke`, `full`, `more`, `status`, `pack` |
| `tests/` | tests on the simulator, on tiny random models and on made-up results |
| `e1e3/` | the experiments and the analysis |

| Experiment | Module | Protocol |
|---|---|---|
| 1 | `e1e3/competence.py` | `PROTOCOL.md` |
| 2 | `e1e3/onechunk.py`, `clips.py` | `PROTOCOL.md` |
| 3 | `e1e3/grasp.py`, `pick_place.py` | `PROTOCOL.md` |
| 4 | `e1e3/success.py` | `PROTOCOL.md` |
| 5 | `e1e3/late.py` | `PROTOCOL_3.md`, section 1 |
| 6 | `e1e3/views.py` | `PROTOCOL_3.md`, section 2 ("run 2" in the later protocols) |
| 7 | `e1e3/parts.py` (episodes), `partchunk.py` (one chunk) | `PROTOCOL_4.md` |
| 8 | `e1e3/scripted.py` (light and camera for Fast-WAM and OpenWAM), `rest.py` (everything else) | `PROTOCOL_5.md`, `PROTOCOL_6.md` ("part 5", "part 6") |
| 9 | `e1e3/bright.py` | `PROTOCOL_7.md` ("part 7") |
| Analysis | `e1e3/results.py` (1-4), `moreresults.py` (5, 6), `partsresults.py` (7), `scriptedresults.py` (8), `brightresults.py` (9) | |

`sim.py` holds the simulator side, `models.py` puts a video into each of the three models, `closedloop.py` runs the episodes.

Not included: the folder `repo/`, a copy of this repository's `src/` (as `repo/wam_interp`), `configs/` and `scripts/e1_simulator_pairs.py` at commit `10e5131`,
and the file of checksums (`SHA256SUMS`). To run the package again, put both back. `../tables.py` needs neither.
