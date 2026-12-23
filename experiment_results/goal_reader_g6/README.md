# G6 · Which goal questions can the reader answer on generated frames? (screen before human labels)

**CORR2 Fast-WAM IDM episodes · 27,952 frames with real, round-trip and generated versions · goal reader hardq-v2**

Before human labels, the reader's agreement with the simulator is screened per question type, on real frames and on the generated frames of the same steps. Of 15 types with both classes present, 6 have generated-frame BA within 0.05 of real-frame BA, 5 have real BA >= 0.85, and only 3 pass both: both moka pots on the stove, black bowl in the bottom drawer, stove turned on.

The human-label page (`scripts/gr3/label_page.py`, `label_page.html`) shows 150 generated frames (50 where the goal state changed in the chunk, 50 where the reader disagrees with the simulator, 50 random) and 40 simulator strips (click the first frame where the answer is Yes), in random order, blinded. The answer key is not in this folder so the page stays blind.

Files: `numbers/screen.json` (per question: frames, positives, BA and accuracy on real and generated frames). Status: waiting on two labelers.
