# Numerical appendix

Generated from the [aggregate JSON](numbers) with [tables.py](tables.py). See [the methods](METHODS.md) for the training designs and clock. The fresh panel is the primary new check. The prior panel had published baseline results. Development informed the procedure and is shown for transparency.

A successful execution supplies one pair ending at T. Exact means no then yes. Late means two no calls, early pair means two yes calls, and reversed means yes then no. An earlier alarm is any yes before the end of a success or a timeout on the available clock. First at T requires a yes at T and silence at every earlier observed step. Ranked higher requires only an increase in score.

BA is balanced accuracy among answered examples. TP and FP are true and false positive counts. Scheduled cells pool repeated observations. Each joint screen considers the same task requirement, policy and appearance on execution and reconstruction, separately for 190 combinations. The last table in each section gives mean absolute object-center error per coordinate in pixels on a 128-pixel grid. The crossing table counts exact pairs by the failed constraint at T−1.

## Fresh starts

### Completion at the first success

| Reader | Exact | Rate | Late | Early pair | Reversed | Yes at T | Timeout FP | Earlier alarm | First at T | Ranked higher |
|---|---|---|---|---|---|---|---|---|---|---|
| `rgb` | 139/260 | 53.5% | 66 | 55 | 0 | 194/260 | 5/40 | 70/300 | 137/260 | 252/260 |
| `both` | 138/260 | 53.1% | 67 | 55 | 0 | 193/260 | 4/40 | 69/300 | 136/260 | 251/260 |
| `history` | 151/260 | 58.1% | 64 | 44 | 1 | 195/260 | 5/40 | 64/300 | 147/260 | 250/260 |
| `combined` | 146/260 | 56.2% | 66 | 48 | 0 | 194/260 | 5/40 | 62/300 | 145/260 | 250/260 |
| `hardq` | 49/260 | 18.8% | 100 | 103 | 8 | 152/260 | 7/40 | 157/300 | 31/260 | 164/260 |
| `cold_both` | 143/260 | 55.0% | 71 | 46 | 0 | 189/260 | 2/40 | 58/300 | 140/260 | 250/260 |
| `cold_history` | 144/260 | 55.4% | 85 | 31 | 0 | 175/260 | 1/40 | 54/300 | 130/260 | 249/260 |
| `cold_rgb` | 136/260 | 52.3% | 75 | 49 | 0 | 185/260 | 1/40 | 67/300 | 130/260 | 245/260 |
| `crop` | 143/260 | 55.0% | 62 | 55 | 0 | 198/260 | 4/40 | 69/300 | 141/260 | 250/260 |
| `history_rgb` | 150/260 | 57.7% | 62 | 47 | 1 | 197/260 | 6/40 | 72/300 | 145/260 | 246/260 |
| `large_ordering` | 135/260 | 51.9% | 65 | 59 | 1 | 194/260 | 7/40 | 82/300 | 129/260 | 249/260 |
| `large_rgb` | 133/260 | 51.2% | 73 | 54 | 0 | 187/260 | 4/40 | 72/300 | 129/260 | 248/260 |
| `noaux_both` | 145/260 | 55.8% | 62 | 53 | 0 | 198/260 | 4/40 | 68/300 | 143/260 | 253/260 |
| `noaux_history` | 150/260 | 57.7% | 64 | 45 | 1 | 195/260 | 6/40 | 72/300 | 144/260 | 251/260 |
| `ordering` | 144/260 | 55.4% | 63 | 53 | 0 | 197/260 | 7/40 | 73/300 | 142/260 | 250/260 |
| `physical` | 145/260 | 55.8% | 63 | 52 | 0 | 197/260 | 6/40 | 64/300 | 143/260 | 253/260 |
| `rule_direct` | 131/260 | 50.4% | 73 | 56 | 0 | 187/260 | 4/40 | 67/300 | 130/260 | 252/260 |
| `rule_direct_history` | 145/260 | 55.8% | 67 | 46 | 2 | 191/260 | 6/40 | 69/300 | 141/260 | 249/260 |
| `schedule_both` | 137/260 | 52.7% | 58 | 65 | 0 | 202/260 | 5/40 | 76/300 | 137/260 | 251/260 |
| `schedule_direct` | 122/260 | 46.9% | 73 | 65 | 0 | 187/260 | 5/40 | 73/300 | 122/260 | 245/260 |
| `schedule_rgb` | 130/260 | 50.0% | 69 | 61 | 0 | 191/260 | 5/40 | 75/300 | 128/260 | 252/260 |
| `v23` | 97/260 | 37.3% | 156 | 7 | 0 | 104/260 | 3/40 | 18/300 | 93/260 | 247/260 |

The earlier four-frame vote reads **110/260** transitions exactly. It fires on 4/40 timeouts at the last frame and on 4/40 at either of the last two frames. It uses different inputs.

### Fixed contrasts

Changes in percentage points with 95% paired intervals, first reader minus second. A negative number is favorable in the last two columns.

| Comparison | Exact | First at T | Any earlier alarm | Timeout FP |
|---|---|---|---|---|
| `both-noaux_both` | -2.7 [-6.3, +1.1] | -2.7 [-6.6, +1.2] | +0.3 [-2.0, +2.7] | +0.0 [+0.0, +0.0] |
| `both-rgb` | -0.4 [-3.9, +3.1] | -0.4 [-4.0, +3.3] | -0.3 [-2.0, +1.7] | -2.5 [-7.1, +0.0] |
| `cold_both-cold_rgb` | +2.7 [-1.9, +7.1] | +3.8 [-0.4, +8.0] | -3.0 [-5.7, +0.0] | +2.5 [+0.0, +7.4] |
| `cold_history-cold_rgb` | +3.1 [-1.6, +7.6] | +0.0 [-4.9, +4.6] | -4.3 [-8.0, -0.7] | +0.0 [-6.5, +5.3] |
| `combined-hardq` | +37.3 [+30.9, +43.8] | +43.8 [+37.7, +50.0] | -31.7 [-38.0, -25.0] | -5.0 [-17.9, +8.6] |
| `combined-rgb` | +2.7 [-0.4, +5.8] | +3.1 [+0.0, +6.3] | -2.7 [-4.7, -0.7] | +0.0 [-5.7, +6.2] |
| `combined-v23` | +18.8 [+12.5, +25.7] | +20.0 [+14.0, +26.4] | +14.7 [+10.7, +19.0] | +5.0 [-2.9, +14.3] |
| `crop-rgb` | +1.5 [-1.1, +4.1] | +1.5 [-1.1, +4.1] | -0.3 [-2.3, +1.7] | -2.5 [-7.1, +0.0] |
| `history-cold_history` | +2.7 [-1.9, +7.1] | +6.5 [+2.3, +10.8] | +3.3 [-0.7, +7.0] | +10.0 [-2.0, +25.0] |
| `history-history_rgb` | +0.4 [-3.1, +3.9] | +0.8 [-2.3, +3.8] | -2.7 [-5.0, -0.3] | -2.5 [-7.1, +0.0] |
| `history-noaux_history` | +0.4 [-2.0, +3.0] | +1.2 [-1.2, +3.7] | -2.7 [-5.0, -0.7] | -2.5 [-7.1, +0.0] |
| `history-ordering` | +2.7 [-1.5, +6.5] | +1.9 [-2.3, +5.6] | -3.0 [-6.3, +0.7] | -5.0 [-13.6, +0.0] |
| `large_ordering-ordering` | -3.5 [-8.3, +1.2] | -5.0 [-10.1, +0.0] | +3.0 [+0.0, +6.0] | +0.0 [-12.9, +11.1] |
| `large_rgb-rgb` | -2.3 [-6.2, +2.0] | -3.1 [-7.0, +1.2] | +0.7 [-3.7, +4.7] | -2.5 [-10.5, +5.6] |
| `ordering-both` | +2.3 [-2.1, +6.8] | +2.3 [-2.2, +6.9] | +1.3 [-0.7, +3.3] | +7.5 [+0.0, +17.1] |
| `physical-rgb` | +2.3 [+0.0, +4.7] | +2.3 [+0.0, +4.7] | -2.0 [-3.7, -0.3] | +2.5 [+0.0, +7.4] |
| `rgb-hardq` | +34.6 [+28.6, +40.4] | +40.8 [+34.8, +46.3] | -29.0 [-36.0, -21.7] | -5.0 [-17.5, +7.3] |
| `rgb-v23` | +16.2 [+10.7, +21.6] | +16.9 [+11.7, +21.9] | +17.3 [+12.3, +22.7] | +5.0 [+0.0, +12.0] |
| `rule_direct-both` | -2.7 [-6.3, +0.8] | -2.3 [-5.9, +1.2] | -0.7 [-3.3, +2.0] | +0.0 [-6.1, +5.9] |
| `rule_direct_history-history` | -2.3 [-4.8, +0.0] | -2.3 [-4.7, +0.0] | +1.7 [-1.3, +5.0] | +2.5 [-10.0, +12.5] |
| `schedule_both-both` | -0.4 [-4.2, +3.6] | +0.4 [-3.4, +4.2] | +2.3 [+0.0, +4.7] | +2.5 [+0.0, +6.7] |
| `schedule_direct-rule_direct` | -3.5 [-6.4, -0.7] | -3.1 [-6.2, +0.0] | +2.0 [-0.3, +4.3] | +2.5 [-4.3, +10.0] |
| `schedule_rgb-rgb` | -3.5 [-6.5, -0.4] | -3.5 [-6.5, -0.4] | +1.7 [-0.7, +4.0] | +0.0 [-5.7, +6.2] |

### Which timing errors could a cutoff address?

The first three counts partition successful pairs at the zero cutoff. An exact call requires a rise across zero. A rise that misses zero could be separated for that pair alone. Different pairs can require incompatible cutoffs. A flat or falling score cannot be corrected by any single increasing threshold rule. The calibrated rule uses a cutoff chosen on development. The reject rule can leave either or both frames undecided.

Coverage counts pairs with both decisions. The last column counts exact calls over all successes, counting deferrals as missed opportunities.

| Reader | Exact | Rose and missed | Flat or fell | Calibrated exact | Calibrated timeout FP | Reject rule coverage | Reject rule exact |
|---|---|---|---|---|---|---|---|
| RGB | 139 | 113 | 8 | 143/260 | 7/40 | 82/260 | 67/260 |
| Physical + crop | 138 | 113 | 9 | 146/260 | 7/40 | 79/260 | 67/260 |
| With history | 151 | 99 | 10 | 137/260 | 9/40 | 47/260 | 34/260 |
| Combined | 146 | 104 | 10 | 149/260 | 6/40 | 59/260 | 47/260 |
| Qwen hardq | 49 | 115 | 96 | 40/260 | 2/40 | 18/260 | 5/260 |

### What can a scalar cutoff recover in hindsight?

Post hoc upper bounds on the 260 successes only. Each row keeps the whole-task score fixed. One cutoff is shared by all attempts, or one is allowed per task. The first-alarm variant also requires silence on every earlier sampled execution frame. The ceilings use all labels and ignore timeouts. They are deliberately optimistic. No threshold is retained.

| Reader | Exact at zero | One cutoff | Per task | First at T at zero | First with one cutoff | First per task |
|---|---|---|---|---|---|---|
| RGB | 139 | 150 | 163 | 137 | 146 | 159 |
| Physical + crop | 138 | 149 | 164 | 136 | 149 | 161 |
| With history | 151 | 151 | 169 | 147 | 147 | 167 |
| Combined | 146 | 161 | 172 | 145 | 158 | 169 |
| Qwen hardq | 49 | 54 | 83 | 31 | 40 | 62 |

### Policy and benchmark

Each reader cell gives **exact transitions / false positives on timeouts**. These are two counts with separate denominators. Use the success count for exact transitions and the remaining attempts for timeout errors.

| Group | Successful attempts | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| FastWAM IDM | 50/60 | 31 / 2 | 33 / 2 | 33 / 2 | 33 / 2 | 12 / 2 |
| Faster-WAM | 48/60 | 25 / 2 | 24 / 1 | 28 / 2 | 25 / 2 | 10 / 3 |
| Long-WAM IDM | 55/60 | 28 / 0 | 25 / 0 | 31 / 0 | 28 / 0 | 9 / 1 |
| LingBot-VA | 53/60 | 25 / 0 | 25 / 0 | 28 / 0 | 29 / 0 | 11 / 0 |
| OpenWAM | 54/60 | 30 / 1 | 31 / 1 | 31 / 1 | 31 / 1 | 7 / 1 |
| LIBERO | 147/150 | 88 / 1 | 87 / 1 | 98 / 1 | 95 / 1 | 31 / 2 |
| LIBERO-Plus | 113/150 | 51 / 4 | 51 / 3 | 53 / 4 | 51 / 4 | 18 / 5 |

### Did both executions succeed?

Post hoc pairing by policy, physical start and seed. Both succeeded in 113 pairs from 28/30 contributing starts. Only ordinary succeeded in 34, only Plus in 0, and neither in 3. The following table uses only common successes. The Plus minus ordinary column is the percentage-point difference with a paired 95% interval. The two executed trajectories may still differ.

| Reader | Ordinary exact | Plus exact | Both | Ordinary only | Plus only | Neither | Plus minus ordinary |
|---|---|---|---|---|---|---|---|
| RGB | 70/113 | 51/113 | 39 | 31 | 12 | 31 | -16.8 [-25.5, -8.3] |
| Physical + crop | 69/113 | 51/113 | 38 | 31 | 13 | 31 | -15.9 [-25.7, -6.2] |
| With history | 77/113 | 53/113 | 43 | 34 | 10 | 26 | -21.2 [-32.5, -9.2] |
| Combined | 75/113 | 51/113 | 39 | 36 | 12 | 26 | -21.2 [-32.7, -8.3] |
| Qwen hardq | 24/113 | 18/113 | 3 | 21 | 15 | 74 | -5.3 [-16.7, +5.9] |

Per policy, each cell gives the two counts of exact transitions in ordinary / Plus order. Both use the common denominator.

| Policy | Common | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| Faster-WAM | 19 | 11 / 8 | 11 / 7 | 14 / 7 | 11 / 8 | 5 / 2 |
| FastWAM IDM | 22 | 15 / 12 | 16 / 13 | 16 / 12 | 16 / 12 | 3 / 8 |
| LingBot-VA | 23 | 13 / 9 | 14 / 8 | 15 / 10 | 17 / 9 | 6 / 4 |
| Long-WAM IDM | 25 | 15 / 10 | 13 / 10 | 16 / 12 | 15 / 10 | 6 / 2 |
| OpenWAM | 24 | 16 / 12 | 15 / 13 | 16 / 12 | 16 / 12 | 4 / 2 |

### PR 56 metrics on this clock

The upstream code scored 18,000 requirements on 9,346 execution images. Negatives within one to five commands of the next positive change form the near set. Change F1 compares consecutive available images, which can be several commands apart. Only 9/260 successes have T−5. The tolerance statistic in the JSON uses the available images only.

| Reader | All requirement BA | Adjacent goal BA | Near false yes | Change F1 |
|---|---|---|---|---|
| RGB | 94.8% | 76.7% | 145/1158 | 0.612 |
| Physical + crop | 94.9% | 76.5% | 153/1158 | 0.621 |
| With history | 94.8% | 78.8% | 131/1158 | 0.639 |
| Combined | 94.9% | 78.1% | 139/1158 | 0.644 |
| Qwen hardq | 88.6% | 57.9% | 365/1158 | 0.224 |

### Training variability in Qwen

The base and all three Qwen fits read the same ending photographs in batches of eight. The mean averages three margins before applying the zero cutoff. Earlier alarms here cover only the last four commands before the end.

| Reader | Exact | Late | Early pair | Reversed | First at T in tail | Timeout FP |
|---|---|---|---|---|---|---|
| base | 7/260 | 139 | 96 | 18 | 2/260 | 7/40 |
| q0 | 49/260 | 98 | 102 | 11 | 39/260 | 6/40 |
| q1 | 33/260 | 68 | 152 | 7 | 22/260 | 8/40 |
| q2 | 44/260 | 83 | 126 | 7 | 35/260 | 3/40 |
| qmean | 49/260 | 77 | 128 | 6 | 38/260 | 5/40 |
| rgb | 139/260 | 66 | 55 | 0 | 138/260 | 5/40 |
| both | 138/260 | 67 | 55 | 0 | 136/260 | 4/40 |
| combined | 146/260 | 66 | 48 | 0 | 145/260 | 5/40 |


| Comparison | Exact difference in points | First in tail difference |
|---|---|---|
| both-qmean | +34.2 [+27.1, +41.4] | +37.7 [+29.8, +45.2] |
| combined-qmean | +37.3 [+30.6, +44.1] | +41.2 [+34.2, +48.1] |
| q0-base | +16.2 [+12.5, +19.9] | +14.2 [+11.7, +17.0] |
| q1-base | +10.0 [+6.8, +13.3] | +7.7 [+5.5, +9.8] |
| q2-base | +14.2 [+10.3, +18.4] | +12.7 [+9.8, +15.9] |
| qmean-base | +16.2 [+12.0, +20.4] | +13.8 [+10.9, +17.1] |
| qmean-q0 | +0.0 [-2.5, +2.6] | -0.4 [-3.2, +2.5] |
| rgb-qmean | +34.6 [+28.4, +40.6] | +38.5 [+31.9, +44.7] |

Re-batching the main fit changed 32 requirement decisions and 28 whole-task decisions across the last five images per episode.

### Single-query replay

Differences from the original batched scores on the first scheduled call of one attempt per task, policy and appearance. The first two rows per stream use the combined reader. The scheduled screen can return yes, no or defer. A different decision on a forecast does not reveal which answer is correct.

| Stream | Reader | Zero goal | Screened goal | Screened requirement |
|---|---|---|---|---|
| Execution | CPU | 0/100 | 0/100 | 0/190 |
| Execution | GPU | 0/100 | 0/100 | 0/190 |
| Execution | Qwen GPU | 0/100 | 1/100 | 1/190 |
| Codec | CPU | 0/100 | 0/100 | 0/190 |
| Codec | GPU | 0/100 | 0/100 | 0/190 |
| Codec | Qwen GPU | 0/100 | 1/100 | 2/190 |
| Forecast | CPU | 0/100 | 0/100 | 0/190 |
| Forecast | GPU | 0/100 | 0/100 | 0/190 |
| Forecast | Qwen GPU | 0/100 | 0/100 | 0/190 |

### Scheduled requirements

All 7,960 complete +8 windows. Execution is the reference for every column. Forecast rows measure agreement with execution. A forecast can depict something different.

| Reader | Stream | TP / positive | FP / negative | BA | Positive coverage | Negative coverage |
|---|---|---|---|---|---|---|
| RGB | Execution | 3965/4196 | 383/11175 | 95.5% | 100.0% | 100.0% |
| RGB | Codec | 3957/4196 | 381/11175 | 95.4% | 100.0% | 100.0% |
| RGB | Forecast | 3961/4196 | 520/11175 | 94.9% | 100.0% | 100.0% |
| Physical + crop | Execution | 3976/4196 | 382/11175 | 95.7% | 100.0% | 100.0% |
| Physical + crop | Codec | 3981/4196 | 382/11175 | 95.7% | 100.0% | 100.0% |
| Physical + crop | Forecast | 3951/4196 | 513/11175 | 94.8% | 100.0% | 100.0% |
| With history | Execution | 3971/4196 | 432/11175 | 95.4% | 100.0% | 100.0% |
| With history | Codec | 3969/4196 | 427/11175 | 95.4% | 100.0% | 100.0% |
| With history | Forecast | 3947/4196 | 557/11175 | 94.5% | 100.0% | 100.0% |
| Combined | Execution | 3979/4196 | 417/11175 | 95.5% | 100.0% | 100.0% |
| Combined | Codec | 3980/4196 | 416/11175 | 95.6% | 100.0% | 100.0% |
| Combined | Forecast | 3961/4196 | 531/11175 | 94.8% | 100.0% | 100.0% |
| Qwen hardq | Execution | 3712/4196 | 847/11175 | 90.4% | 100.0% | 100.0% |
| Qwen hardq | Codec | 3690/4196 | 848/11175 | 90.2% | 100.0% | 100.0% |
| Qwen hardq | Forecast | 3708/4196 | 879/11175 | 90.3% | 100.0% | 100.0% |

### When the requirement changes

Counts of correct +8 execution calls, by whether the requirement changed since the beginning of the window. Copy uses the true starting predicate from the simulator. The other rows use images.

| Reader | Changed | Unchanged |
|---|---|---|
| Copy | 0/197 | 15174/15174 |
| RGB | 174/197 | 14583/15174 |
| Physical + crop | 171/197 | 14598/15174 |
| With history | 173/197 | 14541/15174 |
| Combined | 173/197 | 14564/15174 |
| Qwen hardq | 107/197 | 13933/15174 |

### Abstention on scheduled requirements

| Reader | Stream | TP / positive | FP / negative | BA | Positive coverage | Negative coverage | Joint pass / fail / sparse |
|---|---|---|---|---|---|---|---|
| combined | Execution | 2320/2465 | 364/9210 | 95.1% | 58.7% | 82.4% | 14 / 21 / 155 |
| combined | Codec | 2329/2475 | 362/9202 | 95.1% | 59.0% | 82.3% |  |
| rgb | Execution | 2289/2480 | 323/9126 | 94.4% | 59.1% | 81.7% | 15 / 21 / 154 |
| rgb | Codec | 2283/2479 | 323/9118 | 94.3% | 59.1% | 81.6% |  |
| v23 | Execution | 2238/2350 | 266/9071 | 96.2% | 56.0% | 81.2% | 10 / 22 / 158 |
| v23 | Codec | 2234/2349 | 265/9070 | 96.1% | 56.0% | 81.2% |  |
| hardq | Execution | 2018/2209 | 447/8950 | 93.2% | 52.6% | 80.1% | 5 / 23 / 162 |
| hardq | Codec | 1975/2174 | 432/8935 | 93.0% | 51.8% | 80.0% |  |

### How often does a whole-task yes coincide with executed success?

Each row uses the execution at +8 as the reference. The first view counts every available window. The second keeps just the last available window per attempt, identified retrospectively. Success stops the rollout, and the +8 clock often misses that instant. Neither view is the final-frame test.

A hit requires a yes on a positive window. The denominator for hits includes deferred positives. Yes precision is the share of yes calls coinciding with executed success. On forecasts this measures agreement with execution. It cannot tell us whether the pictured event occurred in the forecast.

| Window | Reader | Rule | Stream | Positive | Hits | Yes on negatives | Hits / yes | Yes precision | Deferred |
|---|---|---|---|---|---|---|---|---|---|
| All | rgb | zero | Execution | 19/7960 | 14/19 | 210/7941 | 14/224 | 6.2% | 0/7960 |
| All | rgb | zero | Codec | 19/7960 | 14/19 | 207/7941 | 14/221 | 6.3% | 0/7960 |
| All | rgb | zero | Forecast | 19/7960 | 11/19 | 281/7941 | 11/292 | 3.8% | 0/7960 |
| All | rgb | selective | Execution | 19/7960 | 9/19 | 110/7941 | 9/119 | 7.6% | 3725/7960 |
| All | rgb | selective | Codec | 19/7960 | 9/19 | 115/7941 | 9/124 | 7.3% | 3731/7960 |
| All | rgb | selective | Forecast | 19/7960 | 6/19 | 135/7941 | 6/141 | 4.3% | 3808/7960 |
| All | combined | zero | Execution | 19/7960 | 15/19 | 215/7941 | 15/230 | 6.5% | 0/7960 |
| All | combined | zero | Codec | 19/7960 | 15/19 | 216/7941 | 15/231 | 6.5% | 0/7960 |
| All | combined | zero | Forecast | 19/7960 | 11/19 | 272/7941 | 11/283 | 3.9% | 0/7960 |
| All | combined | selective | Execution | 19/7960 | 10/19 | 112/7941 | 10/122 | 8.2% | 3667/7960 |
| All | combined | selective | Codec | 19/7960 | 11/19 | 117/7941 | 11/128 | 8.6% | 3668/7960 |
| All | combined | selective | Forecast | 19/7960 | 7/19 | 142/7941 | 7/149 | 4.7% | 3728/7960 |
| All | hardq | zero | Execution | 19/7960 | 11/19 | 328/7941 | 11/339 | 3.2% | 0/7960 |
| All | hardq | zero | Codec | 19/7960 | 10/19 | 332/7941 | 10/342 | 2.9% | 0/7960 |
| All | hardq | zero | Forecast | 19/7960 | 10/19 | 374/7941 | 10/384 | 2.6% | 0/7960 |
| All | hardq | selective | Execution | 19/7960 | 4/19 | 38/7941 | 4/42 | 9.5% | 3912/7960 |
| All | hardq | selective | Codec | 19/7960 | 1/19 | 48/7941 | 1/49 | 2.0% | 3973/7960 |
| All | hardq | selective | Forecast | 19/7960 | 3/19 | 43/7941 | 3/46 | 6.5% | 4028/7960 |
| All | v23 | zero | Execution | 19/7960 | 8/19 | 78/7941 | 8/86 | 9.3% | 0/7960 |
| All | v23 | zero | Codec | 19/7960 | 8/19 | 80/7941 | 8/88 | 9.1% | 0/7960 |
| All | v23 | zero | Forecast | 19/7960 | 5/19 | 108/7941 | 5/113 | 4.4% | 0/7960 |
| All | v23 | selective | Execution | 19/7960 | 6/19 | 40/7941 | 6/46 | 13.0% | 3795/7960 |
| All | v23 | selective | Codec | 19/7960 | 6/19 | 42/7941 | 6/48 | 12.5% | 3804/7960 |
| All | v23 | selective | Forecast | 19/7960 | 4/19 | 60/7941 | 4/64 | 6.2% | 3814/7960 |
| Last | rgb | zero | Execution | 19/300 | 14/19 | 14/281 | 14/28 | 50.0% | 0/300 |
| Last | rgb | zero | Codec | 19/300 | 14/19 | 12/281 | 14/26 | 53.8% | 0/300 |
| Last | rgb | zero | Forecast | 19/300 | 11/19 | 19/281 | 11/30 | 36.7% | 0/300 |
| Last | rgb | selective | Execution | 19/300 | 9/19 | 8/281 | 9/17 | 52.9% | 142/300 |
| Last | rgb | selective | Codec | 19/300 | 9/19 | 8/281 | 9/17 | 52.9% | 141/300 |
| Last | rgb | selective | Forecast | 19/300 | 6/19 | 9/281 | 6/15 | 40.0% | 141/300 |
| Last | combined | zero | Execution | 19/300 | 15/19 | 15/281 | 15/30 | 50.0% | 0/300 |
| Last | combined | zero | Codec | 19/300 | 15/19 | 14/281 | 15/29 | 51.7% | 0/300 |
| Last | combined | zero | Forecast | 19/300 | 11/19 | 19/281 | 11/30 | 36.7% | 0/300 |
| Last | combined | selective | Execution | 19/300 | 10/19 | 10/281 | 10/20 | 50.0% | 135/300 |
| Last | combined | selective | Codec | 19/300 | 11/19 | 9/281 | 11/20 | 55.0% | 135/300 |
| Last | combined | selective | Forecast | 19/300 | 7/19 | 11/281 | 7/18 | 38.9% | 138/300 |
| Last | hardq | zero | Execution | 19/300 | 11/19 | 49/281 | 11/60 | 18.3% | 0/300 |
| Last | hardq | zero | Codec | 19/300 | 10/19 | 50/281 | 10/60 | 16.7% | 0/300 |
| Last | hardq | zero | Forecast | 19/300 | 10/19 | 53/281 | 10/63 | 15.9% | 0/300 |
| Last | hardq | selective | Execution | 19/300 | 4/19 | 9/281 | 4/13 | 30.8% | 186/300 |
| Last | hardq | selective | Codec | 19/300 | 1/19 | 14/281 | 1/15 | 6.7% | 187/300 |
| Last | hardq | selective | Forecast | 19/300 | 3/19 | 14/281 | 3/17 | 17.6% | 184/300 |
| Last | v23 | zero | Execution | 19/300 | 8/19 | 3/281 | 8/11 | 72.7% | 0/300 |
| Last | v23 | zero | Codec | 19/300 | 8/19 | 4/281 | 8/12 | 66.7% | 0/300 |
| Last | v23 | zero | Forecast | 19/300 | 5/19 | 8/281 | 5/13 | 38.5% | 0/300 |
| Last | v23 | selective | Execution | 19/300 | 6/19 | 1/281 | 6/7 | 85.7% | 146/300 |
| Last | v23 | selective | Codec | 19/300 | 6/19 | 1/281 | 6/7 | 85.7% | 147/300 |
| Last | v23 | selective | Forecast | 19/300 | 4/19 | 5/281 | 4/9 | 44.4% | 151/300 |

### Crossing type

| Constraint | Successes | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| contact | 67 | 24 | 21 | 27 | 23 | 6 |
| joint_or_switch | 55 | 47 | 47 | 48 | 47 | 16 |
| mixed | 3 | 0 | 1 | 1 | 1 | 1 |
| spatial_2_to_10mm | 62 | 31 | 30 | 35 | 34 | 8 |
| spatial_over_10mm | 31 | 26 | 26 | 27 | 27 | 11 |
| spatial_up_to_2mm | 42 | 11 | 13 | 13 | 14 | 7 |

### Localization

| Model | All +8 | LIBERO +8 | Plus +8 | Adjacent |
|---|---|---|---|---|
| matched/both | 5.30 | 3.49 | 6.54 | 2.18 |
| matched/crop | 5.00 | 3.07 | 6.33 | 1.96 |
| matched/history | 6.62 | 4.59 | 8.02 | 2.56 |
| noaux/both | 19.13 | 18.42 | 19.62 | 27.12 |
| question_median | 11.90 | 9.50 | 13.55 | 17.04 |

### Physical error on the planning clock

Mean absolute error after applying the same target clipping. Position and height are in millimeters. Door, drawer and switch values are in 1,000 times the native joint coordinate. The contact row reports the wrong-sign percentage.

| Channel | Count | Median | Physical | Physical + crop | History | Direct |
|---|---|---|---|---|---|---|
| x distance | 9420 | 33.29 | 24.83 | 22.75 | 25.17 | 28.14 |
| y distance | 9420 | 79.98 | 32.49 | 28.97 | 32.73 | 45.66 |
| height minimum | 9420 | 23.15 | 13.52 | 12.07 | 12.53 | 15.25 |
| height maximum | 9420 | 31.81 | 22.78 | 17.61 | 19.68 | 27.67 |
| radius | 2482 | 52.45 | 15.00 | 12.87 | 14.67 | 25.97 |
| height | 2482 | 13.55 | 11.13 | 10.68 | 8.74 | 12.94 |
| joint | 1422 | 35.36 | 26.88 | 27.17 | 40.70 | 34.28 |
| switch | 2047 | 886.19 | 589.64 | 441.61 | 476.81 | 674.17 |
| contact | 4529 | 24.8% | 6.4% | 4.3% | 4.6% | 5.6% |

## Prior replication

### Completion at the first success

| Reader | Exact | Rate | Late | Early pair | Reversed | Yes at T | Timeout FP | Earlier alarm | First at T | Ranked higher |
|---|---|---|---|---|---|---|---|---|---|---|
| `rgb` | 92/168 | 54.8% | 44 | 32 | 0 | 124/168 | 2/32 | 38/200 | 91/168 | 160/168 |
| `both` | 91/168 | 54.2% | 43 | 33 | 1 | 124/168 | 1/32 | 38/200 | 91/168 | 161/168 |
| `history` | 96/168 | 57.1% | 38 | 33 | 1 | 129/168 | 2/32 | 42/200 | 95/168 | 160/168 |
| `combined` | 97/168 | 57.7% | 36 | 35 | 0 | 132/168 | 2/32 | 43/200 | 95/168 | 159/168 |
| `hardq` | 39/168 | 23.2% | 57 | 68 | 4 | 107/168 | 4/32 | 103/200 | 25/168 | 111/168 |
| `cold_both` | 85/168 | 50.6% | 52 | 31 | 0 | 116/168 | 0/32 | 39/200 | 85/168 | 155/168 |
| `cold_history` | 94/168 | 56.0% | 47 | 27 | 0 | 121/168 | 1/32 | 41/200 | 92/168 | 153/168 |
| `cold_rgb` | 83/168 | 49.4% | 58 | 26 | 1 | 109/168 | 0/32 | 34/200 | 82/168 | 154/168 |
| `crop` | 88/168 | 52.4% | 43 | 37 | 0 | 125/168 | 2/32 | 42/200 | 87/168 | 160/168 |
| `history_rgb` | 98/168 | 58.3% | 36 | 32 | 2 | 130/168 | 3/32 | 48/200 | 95/168 | 159/168 |
| `large_ordering` | 94/168 | 56.0% | 34 | 40 | 0 | 134/168 | 2/32 | 48/200 | 93/168 | 160/168 |
| `large_rgb` | 92/168 | 54.8% | 38 | 38 | 0 | 130/168 | 2/32 | 47/200 | 92/168 | 158/168 |
| `noaux_both` | 91/168 | 54.2% | 44 | 32 | 1 | 123/168 | 2/32 | 40/200 | 90/168 | 162/168 |
| `noaux_history` | 96/168 | 57.1% | 36 | 35 | 1 | 131/168 | 2/32 | 49/200 | 94/168 | 159/168 |
| `ordering` | 94/168 | 56.0% | 39 | 35 | 0 | 129/168 | 1/32 | 41/200 | 94/168 | 158/168 |
| `physical` | 96/168 | 57.1% | 42 | 30 | 0 | 126/168 | 1/32 | 35/200 | 95/168 | 161/168 |
| `rule_direct` | 92/168 | 54.8% | 47 | 29 | 0 | 121/168 | 1/32 | 35/200 | 91/168 | 161/168 |
| `rule_direct_history` | 94/168 | 56.0% | 47 | 27 | 0 | 121/168 | 2/32 | 37/200 | 93/168 | 160/168 |
| `schedule_both` | 93/168 | 55.4% | 40 | 35 | 0 | 128/168 | 1/32 | 41/200 | 93/168 | 163/168 |
| `schedule_direct` | 89/168 | 53.0% | 42 | 37 | 0 | 126/168 | 1/32 | 41/200 | 89/168 | 158/168 |
| `schedule_rgb` | 92/168 | 54.8% | 41 | 34 | 1 | 126/168 | 2/32 | 40/200 | 92/168 | 161/168 |
| `v23` | 60/168 | 35.7% | 99 | 8 | 1 | 68/168 | 0/32 | 13/200 | 60/168 | 163/168 |

The earlier four-frame vote reads **67/168** transitions exactly. It fires on 2/32 timeouts at the last frame and on 2/32 at either of the last two frames. It uses different inputs.

### Fixed contrasts

Changes in percentage points with 95% paired intervals, first reader minus second. A negative number is favorable in the last two columns.

| Comparison | Exact | First at T | Any earlier alarm | Timeout FP |
|---|---|---|---|---|
| `both-noaux_both` | +0.0 [-3.0, +3.5] | +0.6 [-2.4, +3.8] | -1.0 [-2.5, +0.5] | -3.1 [-7.7, +0.0] |
| `both-rgb` | -0.6 [-2.8, +1.7] | +0.0 [-2.3, +2.4] | +0.0 [-1.5, +1.5] | -3.1 [-7.7, +0.0] |
| `cold_both-cold_rgb` | +1.2 [-3.0, +5.4] | +1.8 [-2.5, +6.2] | +2.5 [+0.0, +5.0] | +0.0 [+0.0, +0.0] |
| `cold_history-cold_rgb` | +6.5 [+2.3, +11.2] | +6.0 [+2.2, +10.3] | +3.5 [-2.0, +9.0] | +3.1 [+0.0, +6.2] |
| `combined-hardq` | +34.5 [+28.3, +40.6] | +41.7 [+36.8, +46.5] | -30.0 [-35.0, -25.0] | -6.2 [-13.3, +3.4] |
| `combined-rgb` | +3.0 [+1.2, +4.8] | +2.4 [+0.6, +4.2] | +2.5 [-0.5, +5.5] | +0.0 [-6.1, +6.9] |
| `combined-v23` | +22.0 [+16.8, +26.9] | +20.8 [+15.9, +25.4] | +15.0 [+10.0, +20.0] | +6.2 [+0.0, +11.8] |
| `crop-rgb` | -2.4 [-5.0, +0.0] | -2.4 [-5.0, +0.0] | +2.0 [-1.0, +4.5] | +0.0 [-6.7, +6.5] |
| `history-cold_history` | +1.2 [-5.4, +7.3] | +1.8 [-5.0, +8.2] | +0.5 [-5.0, +6.0] | +3.1 [+0.0, +8.0] |
| `history-history_rgb` | -1.2 [-4.0, +1.7] | +0.0 [-3.5, +3.5] | -3.0 [-6.5, +1.0] | -3.1 [-7.7, +0.0] |
| `history-noaux_history` | +0.0 [-2.5, +2.4] | +0.6 [-2.5, +3.5] | -3.5 [-6.5, -0.5] | +0.0 [+0.0, +0.0] |
| `history-ordering` | +1.2 [-2.9, +5.1] | +0.6 [-3.5, +4.4] | +0.5 [-2.5, +3.5] | +3.1 [+0.0, +8.0] |
| `large_ordering-ordering` | +0.0 [-4.2, +4.3] | -0.6 [-5.3, +4.3] | +3.5 [-1.5, +8.5] | +3.1 [+0.0, +7.7] |
| `large_rgb-rgb` | +0.0 [-4.2, +4.7] | +0.6 [-3.6, +5.2] | +4.5 [+1.0, +8.0] | +0.0 [+0.0, +0.0] |
| `ordering-both` | +1.8 [-1.8, +5.2] | +1.8 [-1.8, +5.2] | +1.5 [-1.5, +4.5] | +0.0 [+0.0, +0.0] |
| `physical-rgb` | +2.4 [+0.6, +4.2] | +2.4 [+0.6, +4.2] | -1.5 [-3.0, +0.0] | -3.1 [-7.7, +0.0] |
| `rgb-hardq` | +31.5 [+25.5, +37.4] | +39.3 [+34.1, +44.3] | -32.5 [-36.5, -28.5] | -6.2 [-11.1, +0.0] |
| `rgb-v23` | +19.0 [+14.3, +23.3] | +18.5 [+13.5, +23.0] | +12.5 [+7.0, +18.0] | +6.2 [+0.0, +11.1] |
| `rule_direct-both` | +0.6 [-3.6, +4.5] | +0.0 [-3.8, +3.5] | -1.5 [-3.5, +0.5] | +0.0 [+0.0, +0.0] |
| `rule_direct_history-history` | -1.2 [-4.8, +2.5] | -1.2 [-4.8, +2.5] | -2.5 [-7.5, +2.5] | +0.0 [+0.0, +0.0] |
| `schedule_both-both` | +1.2 [-2.0, +4.3] | +1.2 [-2.0, +4.3] | +1.5 [-1.5, +4.5] | +0.0 [+0.0, +0.0] |
| `schedule_direct-rule_direct` | -1.8 [-4.2, +1.2] | -1.2 [-4.0, +1.8] | +3.0 [-1.5, +7.5] | +0.0 [+0.0, +0.0] |
| `schedule_rgb-rgb` | +0.0 [-2.4, +2.5] | +0.6 [-1.8, +3.2] | +1.0 [-2.0, +4.0] | +0.0 [+0.0, +0.0] |

### Which timing errors could a cutoff address?

The first three counts partition successful pairs at the zero cutoff. An exact call requires a rise across zero. A rise that misses zero could be separated for that pair alone. Different pairs can require incompatible cutoffs. A flat or falling score cannot be corrected by any single increasing threshold rule. The calibrated rule uses a cutoff chosen on development. The reject rule can leave either or both frames undecided.

Coverage counts pairs with both decisions. The last column counts exact calls over all successes, counting deferrals as missed opportunities.

| Reader | Exact | Rose and missed | Flat or fell | Calibrated exact | Calibrated timeout FP | Reject rule coverage | Reject rule exact |
|---|---|---|---|---|---|---|---|
| RGB | 92 | 68 | 8 | 93/168 | 2/32 | 57/168 | 52/168 |
| Physical + crop | 91 | 70 | 7 | 95/168 | 2/32 | 53/168 | 48/168 |
| With history | 96 | 64 | 8 | 91/168 | 3/32 | 31/168 | 21/168 |
| Combined | 97 | 62 | 9 | 98/168 | 2/32 | 43/168 | 33/168 |
| Qwen hardq | 39 | 72 | 57 | 39/168 | 1/32 | 8/168 | 4/168 |

### What can a scalar cutoff recover in hindsight?

Post hoc upper bounds on the 168 successes only. Each row keeps the whole-task score fixed. One cutoff is shared by all attempts, or one is allowed per task. The first-alarm variant also requires silence on every earlier sampled execution frame. The ceilings use all labels and ignore timeouts. They are deliberately optimistic. No threshold is retained.

| Reader | Exact at zero | One cutoff | Per task | First at T at zero | First with one cutoff | First per task |
|---|---|---|---|---|---|---|
| RGB | 92 | 97 | 115 | 91 | 96 | 112 |
| Physical + crop | 91 | 100 | 113 | 91 | 97 | 110 |
| With history | 96 | 98 | 114 | 95 | 98 | 111 |
| Combined | 97 | 100 | 113 | 95 | 100 | 109 |
| Qwen hardq | 39 | 46 | 65 | 25 | 37 | 53 |

### Policy and benchmark

Each reader cell gives **exact transitions / false positives on timeouts**. These are two counts with separate denominators. Use the success count for exact transitions and the remaining attempts for timeout errors.

| Group | Successful attempts | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| FastWAM IDM | 32/40 | 17 / 0 | 17 / 0 | 17 / 1 | 17 / 1 | 10 / 1 |
| Faster-WAM | 36/40 | 25 / 0 | 24 / 0 | 22 / 0 | 22 / 0 | 9 / 0 |
| Long-WAM IDM | 32/40 | 15 / 2 | 15 / 1 | 19 / 1 | 17 / 1 | 7 / 2 |
| LingBot-VA | 31/40 | 14 / 0 | 14 / 0 | 18 / 0 | 19 / 0 | 7 / 0 |
| OpenWAM | 37/40 | 21 / 0 | 21 / 0 | 20 / 0 | 22 / 0 | 6 / 1 |
| LIBERO | 98/100 | 66 / 1 | 64 / 1 | 67 / 1 | 69 / 1 | 25 / 1 |
| LIBERO-Plus | 70/100 | 26 / 1 | 27 / 0 | 29 / 1 | 28 / 1 | 14 / 3 |

### Did both executions succeed?

Post hoc pairing by policy, physical start and seed. Both succeeded in 70 pairs from 18/20 contributing starts. Only ordinary succeeded in 28, only Plus in 0, and neither in 2. The following table uses only common successes. The Plus minus ordinary column is the percentage-point difference with a paired 95% interval. The two executed trajectories may still differ.

| Reader | Ordinary exact | Plus exact | Both | Ordinary only | Plus only | Neither | Plus minus ordinary |
|---|---|---|---|---|---|---|---|
| RGB | 52/70 | 26/70 | 24 | 28 | 2 | 16 | -37.1 [-47.9, -26.8] |
| Physical + crop | 51/70 | 27/70 | 23 | 28 | 4 | 15 | -34.3 [-44.6, -23.9] |
| With history | 51/70 | 29/70 | 24 | 27 | 5 | 14 | -31.4 [-42.0, -21.3] |
| Combined | 54/70 | 28/70 | 25 | 29 | 3 | 13 | -37.1 [-47.8, -26.2] |
| Qwen hardq | 18/70 | 14/70 | 9 | 9 | 5 | 47 | -5.7 [-12.1, +0.0] |

Per policy, each cell gives the two counts of exact transitions in ordinary / Plus order. Both use the common denominator.

| Policy | Common | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| Faster-WAM | 16 | 13 / 9 | 13 / 9 | 11 / 8 | 12 / 8 | 5 / 3 |
| FastWAM IDM | 12 | 9 / 4 | 9 / 4 | 9 / 4 | 9 / 4 | 4 / 4 |
| LingBot-VA | 12 | 8 / 4 | 8 / 4 | 11 / 5 | 11 / 6 | 4 / 3 |
| Long-WAM IDM | 13 | 9 / 2 | 9 / 2 | 9 / 5 | 9 / 3 | 2 / 2 |
| OpenWAM | 17 | 13 / 7 | 12 / 8 | 11 / 7 | 13 / 7 | 3 / 2 |

### PR 56 metrics on this clock

The upstream code scored 12,652 requirements on 6,558 execution images. Negatives within one to five commands of the next positive change form the near set. Change F1 compares consecutive available images, which can be several commands apart. Only 9/168 successes have T−5. The tolerance statistic in the JSON uses the available images only.

| Reader | All requirement BA | Adjacent goal BA | Near false yes | Change F1 |
|---|---|---|---|---|
| RGB | 96.3% | 77.4% | 77/757 | 0.626 |
| Physical + crop | 95.8% | 76.8% | 79/757 | 0.632 |
| With history | 95.6% | 78.3% | 88/757 | 0.623 |
| Combined | 95.8% | 78.9% | 89/757 | 0.616 |
| Qwen hardq | 89.9% | 60.4% | 255/757 | 0.218 |

### Training variability in Qwen

The base and all three Qwen fits read the same ending photographs in batches of eight. The mean averages three margins before applying the zero cutoff. Earlier alarms here cover only the last four commands before the end.

| Reader | Exact | Late | Early pair | Reversed | First at T in tail | Timeout FP |
|---|---|---|---|---|---|---|
| base | 3/168 | 103 | 54 | 8 | 2/168 | 5/32 |
| q0 | 39/168 | 54 | 68 | 7 | 32/168 | 4/32 |
| q1 | 28/168 | 38 | 99 | 3 | 21/168 | 5/32 |
| q2 | 32/168 | 52 | 80 | 4 | 28/168 | 5/32 |
| qmean | 36/168 | 45 | 84 | 3 | 31/168 | 5/32 |
| rgb | 92/168 | 44 | 32 | 0 | 91/168 | 2/32 |
| both | 91/168 | 43 | 33 | 1 | 91/168 | 1/32 |
| combined | 97/168 | 36 | 35 | 0 | 96/168 | 2/32 |


| Comparison | Exact difference in points | First in tail difference |
|---|---|---|
| both-qmean | +32.7 [+26.0, +39.4] | +35.7 [+30.2, +41.0] |
| combined-qmean | +36.3 [+29.3, +43.2] | +38.7 [+32.5, +44.5] |
| q0-base | +21.4 [+17.2, +25.6] | +17.9 [+15.7, +20.0] |
| q1-base | +14.9 [+10.1, +19.6] | +11.3 [+7.6, +15.0] |
| q2-base | +17.3 [+13.3, +21.2] | +15.5 [+13.0, +18.0] |
| qmean-base | +19.6 [+15.2, +24.1] | +17.3 [+14.7, +20.0] |
| qmean-q0 | -1.8 [-4.3, +0.6] | -0.6 [-2.5, +1.8] |
| rgb-qmean | +33.3 [+26.9, +39.7] | +35.7 [+30.1, +41.0] |

Re-batching the main fit changed 31 requirement decisions and 21 whole-task decisions across the last five images per episode.

### Single-query replay

Differences from the original batched scores on the first scheduled call of one attempt per task, policy and appearance. The first two rows per stream use the combined reader. The scheduled screen can return yes, no or defer. A different decision on a forecast does not reveal which answer is correct.

| Stream | Reader | Zero goal | Screened goal | Screened requirement |
|---|---|---|---|---|
| Execution | CPU | 0/100 | 0/100 | 0/190 |
| Execution | GPU | 0/100 | 0/100 | 0/190 |
| Execution | Qwen GPU | 0/100 | 0/100 | 0/190 |
| Codec | CPU | 0/100 | 0/100 | 0/190 |
| Codec | GPU | 0/100 | 0/100 | 0/190 |
| Codec | Qwen GPU | 0/100 | 1/100 | 1/190 |
| Forecast | CPU | 0/100 | 0/100 | 0/190 |
| Forecast | GPU | 0/100 | 0/100 | 0/190 |
| Forecast | Qwen GPU | 0/100 | 1/100 | 1/190 |

### Scheduled requirements

All 5,633 complete +8 windows. Execution is the reference for every column. Forecast rows measure agreement with execution. A forecast can depict something different.

| Reader | Stream | TP / positive | FP / negative | BA | Positive coverage | Negative coverage |
|---|---|---|---|---|---|---|
| RGB | Execution | 2565/2668 | 196/8229 | 96.9% | 100.0% | 100.0% |
| RGB | Codec | 2561/2668 | 193/8229 | 96.8% | 100.0% | 100.0% |
| RGB | Forecast | 2530/2668 | 272/8229 | 95.8% | 100.0% | 100.0% |
| Physical + crop | Execution | 2533/2668 | 174/8229 | 96.4% | 100.0% | 100.0% |
| Physical + crop | Codec | 2533/2668 | 179/8229 | 96.4% | 100.0% | 100.0% |
| Physical + crop | Forecast | 2516/2668 | 250/8229 | 95.6% | 100.0% | 100.0% |
| With history | Execution | 2528/2668 | 201/8229 | 96.2% | 100.0% | 100.0% |
| With history | Codec | 2523/2668 | 205/8229 | 96.0% | 100.0% | 100.0% |
| With history | Forecast | 2513/2668 | 281/8229 | 95.4% | 100.0% | 100.0% |
| Combined | Execution | 2528/2668 | 192/8229 | 96.2% | 100.0% | 100.0% |
| Combined | Codec | 2520/2668 | 189/8229 | 96.1% | 100.0% | 100.0% |
| Combined | Forecast | 2511/2668 | 252/8229 | 95.5% | 100.0% | 100.0% |
| Qwen hardq | Execution | 2425/2668 | 644/8229 | 91.5% | 100.0% | 100.0% |
| Qwen hardq | Codec | 2401/2668 | 611/8229 | 91.3% | 100.0% | 100.0% |
| Qwen hardq | Forecast | 2426/2668 | 681/8229 | 91.3% | 100.0% | 100.0% |

### When the requirement changes

Counts of correct +8 execution calls, by whether the requirement changed since the beginning of the window. Copy uses the true starting predicate from the simulator. The other rows use images.

| Reader | Changed | Unchanged |
|---|---|---|
| Copy | 0/136 | 10761/10761 |
| RGB | 122/136 | 10476/10761 |
| Physical + crop | 120/136 | 10468/10761 |
| With history | 123/136 | 10433/10761 |
| Combined | 120/136 | 10445/10761 |
| Qwen hardq | 82/136 | 9928/10761 |

### Abstention on scheduled requirements

| Reader | Stream | TP / positive | FP / negative | BA | Positive coverage | Negative coverage | Joint pass / fail / sparse |
|---|---|---|---|---|---|---|---|
| combined | Execution | 1444/1526 | 105/6708 | 96.5% | 57.2% | 81.5% | 10 / 11 / 169 |
| combined | Codec | 1444/1533 | 99/6703 | 96.4% | 57.5% | 81.5% |  |
| rgb | Execution | 1454/1537 | 118/6621 | 96.4% | 57.6% | 80.5% | 9 / 11 / 170 |
| rgb | Codec | 1450/1537 | 117/6612 | 96.3% | 57.6% | 80.3% |  |
| v23 | Execution | 1449/1546 | 134/6835 | 95.9% | 57.9% | 83.1% | 10 / 9 / 171 |
| v23 | Codec | 1444/1543 | 130/6831 | 95.8% | 57.8% | 83.0% |  |
| hardq | Execution | 1304/1385 | 314/6590 | 94.7% | 51.9% | 80.1% | 4 / 13 / 173 |
| hardq | Codec | 1281/1374 | 278/6530 | 94.5% | 51.5% | 79.4% |  |

### How often does a whole-task yes coincide with executed success?

Each row uses the execution at +8 as the reference. The first view counts every available window. The second keeps just the last available window per attempt, identified retrospectively. Success stops the rollout, and the +8 clock often misses that instant. Neither view is the final-frame test.

A hit requires a yes on a positive window. The denominator for hits includes deferred positives. Yes precision is the share of yes calls coinciding with executed success. On forecasts this measures agreement with execution. It cannot tell us whether the pictured event occurred in the forecast.

| Window | Reader | Rule | Stream | Positive | Hits | Yes on negatives | Hits / yes | Yes precision | Deferred |
|---|---|---|---|---|---|---|---|---|---|
| All | rgb | zero | Execution | 13/5633 | 11/13 | 95/5620 | 11/106 | 10.4% | 0/5633 |
| All | rgb | zero | Codec | 13/5633 | 11/13 | 90/5620 | 11/101 | 10.9% | 0/5633 |
| All | rgb | zero | Forecast | 13/5633 | 8/13 | 104/5620 | 8/112 | 7.1% | 0/5633 |
| All | rgb | selective | Execution | 13/5633 | 9/13 | 36/5620 | 9/45 | 20.0% | 2705/5633 |
| All | rgb | selective | Codec | 13/5633 | 9/13 | 35/5620 | 9/44 | 20.5% | 2709/5633 |
| All | rgb | selective | Forecast | 13/5633 | 5/13 | 48/5620 | 5/53 | 9.4% | 2755/5633 |
| All | combined | zero | Execution | 13/5633 | 11/13 | 106/5620 | 11/117 | 9.4% | 0/5633 |
| All | combined | zero | Codec | 13/5633 | 11/13 | 103/5620 | 11/114 | 9.6% | 0/5633 |
| All | combined | zero | Forecast | 13/5633 | 8/13 | 118/5620 | 8/126 | 6.3% | 0/5633 |
| All | combined | selective | Execution | 13/5633 | 9/13 | 54/5620 | 9/63 | 14.3% | 2624/5633 |
| All | combined | selective | Codec | 13/5633 | 9/13 | 53/5620 | 9/62 | 14.5% | 2624/5633 |
| All | combined | selective | Forecast | 13/5633 | 6/13 | 70/5620 | 6/76 | 7.9% | 2698/5633 |
| All | hardq | zero | Execution | 13/5633 | 8/13 | 269/5620 | 8/277 | 2.9% | 0/5633 |
| All | hardq | zero | Codec | 13/5633 | 7/13 | 249/5620 | 7/256 | 2.7% | 0/5633 |
| All | hardq | zero | Forecast | 13/5633 | 6/13 | 250/5620 | 6/256 | 2.3% | 0/5633 |
| All | hardq | selective | Execution | 13/5633 | 2/13 | 44/5620 | 2/46 | 4.3% | 2677/5633 |
| All | hardq | selective | Codec | 13/5633 | 1/13 | 35/5620 | 1/36 | 2.8% | 2742/5633 |
| All | hardq | selective | Forecast | 13/5633 | 2/13 | 27/5620 | 2/29 | 6.9% | 2790/5633 |
| All | v23 | zero | Execution | 13/5633 | 7/13 | 33/5620 | 7/40 | 17.5% | 0/5633 |
| All | v23 | zero | Codec | 13/5633 | 7/13 | 35/5620 | 7/42 | 16.7% | 0/5633 |
| All | v23 | zero | Forecast | 13/5633 | 7/13 | 52/5620 | 7/59 | 11.9% | 0/5633 |
| All | v23 | selective | Execution | 13/5633 | 5/13 | 17/5620 | 5/22 | 22.7% | 2442/5633 |
| All | v23 | selective | Codec | 13/5633 | 5/13 | 17/5620 | 5/22 | 22.7% | 2447/5633 |
| All | v23 | selective | Forecast | 13/5633 | 5/13 | 23/5620 | 5/28 | 17.9% | 2452/5633 |
| Last | rgb | zero | Execution | 13/200 | 11/13 | 8/187 | 11/19 | 57.9% | 0/200 |
| Last | rgb | zero | Codec | 13/200 | 11/13 | 8/187 | 11/19 | 57.9% | 0/200 |
| Last | rgb | zero | Forecast | 13/200 | 8/13 | 9/187 | 8/17 | 47.1% | 0/200 |
| Last | rgb | selective | Execution | 13/200 | 9/13 | 3/187 | 9/12 | 75.0% | 86/200 |
| Last | rgb | selective | Codec | 13/200 | 9/13 | 3/187 | 9/12 | 75.0% | 87/200 |
| Last | rgb | selective | Forecast | 13/200 | 5/13 | 4/187 | 5/9 | 55.6% | 90/200 |
| Last | combined | zero | Execution | 13/200 | 11/13 | 10/187 | 11/21 | 52.4% | 0/200 |
| Last | combined | zero | Codec | 13/200 | 11/13 | 9/187 | 11/20 | 55.0% | 0/200 |
| Last | combined | zero | Forecast | 13/200 | 8/13 | 10/187 | 8/18 | 44.4% | 0/200 |
| Last | combined | selective | Execution | 13/200 | 9/13 | 3/187 | 9/12 | 75.0% | 82/200 |
| Last | combined | selective | Codec | 13/200 | 9/13 | 3/187 | 9/12 | 75.0% | 82/200 |
| Last | combined | selective | Forecast | 13/200 | 6/13 | 5/187 | 6/11 | 54.5% | 85/200 |
| Last | hardq | zero | Execution | 13/200 | 8/13 | 38/187 | 8/46 | 17.4% | 0/200 |
| Last | hardq | zero | Codec | 13/200 | 7/13 | 35/187 | 7/42 | 16.7% | 0/200 |
| Last | hardq | zero | Forecast | 13/200 | 6/13 | 40/187 | 6/46 | 13.0% | 0/200 |
| Last | hardq | selective | Execution | 13/200 | 2/13 | 14/187 | 2/16 | 12.5% | 119/200 |
| Last | hardq | selective | Codec | 13/200 | 1/13 | 11/187 | 1/12 | 8.3% | 121/200 |
| Last | hardq | selective | Forecast | 13/200 | 2/13 | 10/187 | 2/12 | 16.7% | 118/200 |
| Last | v23 | zero | Execution | 13/200 | 7/13 | 2/187 | 7/9 | 77.8% | 0/200 |
| Last | v23 | zero | Codec | 13/200 | 7/13 | 2/187 | 7/9 | 77.8% | 0/200 |
| Last | v23 | zero | Forecast | 13/200 | 7/13 | 3/187 | 7/10 | 70.0% | 0/200 |
| Last | v23 | selective | Execution | 13/200 | 5/13 | 0/187 | 5/5 | 100.0% | 93/200 |
| Last | v23 | selective | Codec | 13/200 | 5/13 | 0/187 | 5/5 | 100.0% | 94/200 |
| Last | v23 | selective | Forecast | 13/200 | 5/13 | 1/187 | 5/6 | 83.3% | 90/200 |

### Crossing type

| Constraint | Successes | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| contact | 43 | 13 | 12 | 17 | 18 | 3 |
| joint_or_switch | 32 | 22 | 23 | 22 | 22 | 12 |
| mixed | 3 | 1 | 1 | 0 | 1 | 0 |
| spatial_2_to_10mm | 35 | 22 | 23 | 23 | 22 | 10 |
| spatial_over_10mm | 28 | 24 | 24 | 24 | 25 | 13 |
| spatial_up_to_2mm | 27 | 10 | 8 | 10 | 9 | 1 |

### Localization

| Model | All +8 | LIBERO +8 | Plus +8 | Adjacent |
|---|---|---|---|---|
| matched/both | 5.13 | 3.85 | 5.93 | 1.81 |
| matched/crop | 4.66 | 3.44 | 5.42 | 1.64 |
| matched/history | 6.50 | 4.97 | 7.47 | 2.12 |
| noaux/both | 19.40 | 19.00 | 19.66 | 26.85 |
| question_median | 11.73 | 10.01 | 12.82 | 16.84 |

### Physical error on the planning clock

Mean absolute error after applying the same target clipping. Position and height are in millimeters. Door, drawer and switch values are in 1,000 times the native joint coordinate. The contact row reports the wrong-sign percentage.

| Channel | Count | Median | Physical | Physical + crop | History | Direct |
|---|---|---|---|---|---|---|
| x distance | 6436 | 31.31 | 24.77 | 23.68 | 25.10 | 29.14 |
| y distance | 6436 | 78.63 | 34.03 | 30.78 | 34.49 | 47.96 |
| height minimum | 6436 | 22.51 | 13.50 | 11.79 | 11.71 | 15.93 |
| height maximum | 6436 | 30.58 | 22.65 | 18.48 | 18.67 | 29.71 |
| radius | 1959 | 66.49 | 15.14 | 12.45 | 15.60 | 24.22 |
| height | 1959 | 14.23 | 12.13 | 11.58 | 10.29 | 13.15 |
| joint | 1216 | 18.90 | 62.92 | 91.15 | 130.41 | 132.53 |
| switch | 1286 | 557.86 | 282.47 | 226.14 | 251.86 | 287.20 |
| contact | 3245 | 23.5% | 6.1% | 6.0% | 5.2% | 5.4% |

## Development

### Completion at the first success

| Reader | Exact | Rate | Late | Early pair | Reversed | Yes at T | Timeout FP | Earlier alarm | First at T | Ranked higher |
|---|---|---|---|---|---|---|---|---|---|---|
| `rgb` | 85/167 | 50.9% | 45 | 36 | 1 | 121/167 | 3/33 | 53/200 | 83/167 | 153/167 |
| `both` | 83/167 | 49.7% | 50 | 33 | 1 | 116/167 | 3/33 | 45/200 | 82/167 | 159/167 |
| `history` | 90/167 | 53.9% | 50 | 27 | 0 | 117/167 | 2/33 | 45/200 | 89/167 | 155/167 |
| `combined` | 87/167 | 52.1% | 49 | 31 | 0 | 118/167 | 3/33 | 47/200 | 86/167 | 158/167 |
| `hardq` | 24/167 | 14.4% | 63 | 76 | 4 | 100/167 | 9/33 | 115/200 | 14/167 | 108/167 |
| `cold_both` | 78/167 | 46.7% | 56 | 33 | 0 | 111/167 | 2/33 | 45/200 | 75/167 | 157/167 |
| `cold_history` | 96/167 | 57.5% | 38 | 33 | 0 | 129/167 | 1/33 | 60/200 | 84/167 | 158/167 |
| `cold_rgb` | 84/167 | 50.3% | 53 | 30 | 0 | 114/167 | 2/33 | 43/200 | 82/167 | 155/167 |
| `crop` | 86/167 | 51.5% | 49 | 32 | 0 | 118/167 | 3/33 | 49/200 | 84/167 | 155/167 |
| `history_rgb` | 88/167 | 52.7% | 44 | 35 | 0 | 123/167 | 2/33 | 55/200 | 87/167 | 153/167 |
| `large_ordering` | 86/167 | 51.5% | 43 | 38 | 0 | 124/167 | 5/33 | 52/200 | 83/167 | 158/167 |
| `large_rgb` | 88/167 | 52.7% | 46 | 33 | 0 | 121/167 | 3/33 | 48/200 | 85/167 | 157/167 |
| `noaux_both` | 83/167 | 49.7% | 49 | 34 | 1 | 117/167 | 3/33 | 52/200 | 82/167 | 153/167 |
| `noaux_history` | 89/167 | 53.3% | 46 | 32 | 0 | 121/167 | 2/33 | 51/200 | 87/167 | 155/167 |
| `ordering` | 92/167 | 55.1% | 43 | 32 | 0 | 124/167 | 3/33 | 50/200 | 91/167 | 158/167 |
| `physical` | 84/167 | 50.3% | 49 | 34 | 0 | 118/167 | 3/33 | 45/200 | 83/167 | 156/167 |
| `rule_direct` | 84/167 | 50.3% | 51 | 32 | 0 | 116/167 | 3/33 | 40/200 | 83/167 | 160/167 |
| `rule_direct_history` | 89/167 | 53.3% | 48 | 30 | 0 | 119/167 | 2/33 | 46/200 | 84/167 | 159/167 |
| `schedule_both` | 84/167 | 50.3% | 50 | 33 | 0 | 117/167 | 3/33 | 39/200 | 84/167 | 161/167 |
| `schedule_direct` | 84/167 | 50.3% | 45 | 38 | 0 | 122/167 | 2/33 | 45/200 | 83/167 | 161/167 |
| `schedule_rgb` | 86/167 | 51.5% | 45 | 36 | 0 | 122/167 | 2/33 | 44/200 | 85/167 | 157/167 |
| `v23` | 67/167 | 40.1% | 90 | 8 | 2 | 75/167 | 2/33 | 20/200 | 65/167 | 151/167 |

The earlier four-frame vote reads **71/167** transitions exactly. It fires on 1/33 timeouts at the last frame and on 1/33 at either of the last two frames. It uses different inputs.

### Fixed contrasts

Changes in percentage points with 95% paired intervals, first reader minus second. A negative number is favorable in the last two columns.

| Comparison | Exact | First at T | Any earlier alarm | Timeout FP |
|---|---|---|---|---|
| `both-noaux_both` | +0.0 [-2.9, +2.9] | +0.0 [-2.9, +2.9] | -3.5 [-6.5, -0.5] | +0.0 [+0.0, +0.0] |
| `both-rgb` | -1.2 [-3.7, +1.2] | -0.6 [-3.4, +1.9] | -4.0 [-7.0, -1.0] | +0.0 [+0.0, +0.0] |
| `cold_both-cold_rgb` | -3.6 [-6.7, -0.6] | -4.2 [-7.5, -0.6] | +1.0 [-0.5, +2.5] | +0.0 [+0.0, +0.0] |
| `cold_history-cold_rgb` | +7.2 [+2.4, +11.9] | +1.2 [-3.7, +6.2] | +8.5 [+5.5, +11.5] | -3.0 [-13.8, +6.1] |
| `combined-hardq` | +37.7 [+30.4, +45.9] | +43.1 [+36.9, +50.0] | -34.0 [-40.0, -28.0] | -18.2 [-24.4, -8.0] |
| `combined-rgb` | +1.2 [-1.8, +4.2] | +1.8 [-1.8, +5.2] | -3.0 [-5.5, -0.5] | +0.0 [+0.0, +0.0] |
| `combined-v23` | +12.0 [+6.1, +18.0] | +12.6 [+6.6, +18.7] | +13.5 [+10.0, +17.0] | +3.0 [+0.0, +8.7] |
| `crop-rgb` | +0.6 [-2.4, +3.7] | +0.6 [-1.9, +3.2] | -2.0 [-3.5, -0.5] | +0.0 [+0.0, +0.0] |
| `history-cold_history` | -3.6 [-8.7, +1.7] | +3.0 [-1.3, +7.4] | -7.5 [-13.0, -2.0] | +3.0 [+0.0, +7.7] |
| `history-history_rgb` | +1.2 [-2.0, +4.2] | +1.2 [-2.0, +4.2] | -5.0 [-7.0, -3.0] | +0.0 [+0.0, +0.0] |
| `history-noaux_history` | +0.6 [-1.9, +2.7] | +1.2 [-1.3, +3.4] | -3.0 [-4.5, -1.5] | +0.0 [+0.0, +0.0] |
| `history-ordering` | -1.2 [-6.5, +4.0] | -1.2 [-6.9, +4.4] | -2.5 [-5.5, +0.0] | -3.0 [-8.7, +0.0] |
| `large_ordering-ordering` | -3.6 [-9.2, +2.4] | -4.8 [-10.5, +1.2] | +1.0 [-3.0, +5.0] | +6.1 [+0.0, +13.3] |
| `large_rgb-rgb` | +1.8 [-2.3, +5.9] | +1.2 [-2.9, +5.4] | -2.5 [-6.5, +1.5] | +0.0 [+0.0, +0.0] |
| `ordering-both` | +5.4 [+0.0, +10.3] | +5.4 [+0.0, +10.3] | +2.5 [-1.0, +6.0] | +0.0 [+0.0, +0.0] |
| `physical-rgb` | -0.6 [-2.9, +1.7] | +0.0 [-1.9, +1.8] | -4.0 [-7.0, -1.0] | +0.0 [+0.0, +0.0] |
| `rgb-hardq` | +36.5 [+29.6, +44.4] | +41.3 [+35.1, +48.1] | -31.0 [-36.0, -26.0] | -18.2 [-24.4, -8.0] |
| `rgb-v23` | +10.8 [+4.7, +17.1] | +10.8 [+4.5, +17.2] | +16.5 [+13.5, +20.0] | +3.0 [+0.0, +8.7] |
| `rule_direct-both` | +0.6 [-3.0, +4.5] | +0.6 [-2.8, +4.2] | -2.5 [-5.0, +0.0] | +0.0 [+0.0, +0.0] |
| `rule_direct_history-history` | -0.6 [-4.2, +3.0] | -3.0 [-6.0, +0.0] | +0.5 [-2.5, +3.5] | +0.0 [+0.0, +0.0] |
| `schedule_both-both` | +0.6 [-1.8, +3.1] | +1.2 [-1.2, +3.8] | -3.0 [-6.0, +0.0] | +0.0 [+0.0, +0.0] |
| `schedule_direct-rule_direct` | +0.0 [-4.5, +4.0] | +0.0 [-4.5, +4.0] | +2.5 [+1.0, +4.0] | -3.0 [-8.7, +0.0] |
| `schedule_rgb-rgb` | +0.6 [-2.8, +4.1] | +1.2 [-2.5, +5.2] | -4.5 [-9.5, +0.0] | -3.0 [-8.7, +0.0] |

### Which timing errors could a cutoff address?

The first three counts partition successful pairs at the zero cutoff. An exact call requires a rise across zero. A rise that misses zero could be separated for that pair alone. Different pairs can require incompatible cutoffs. A flat or falling score cannot be corrected by any single increasing threshold rule. The calibrated rule uses a cutoff chosen on development. The reject rule can leave either or both frames undecided.

Coverage counts pairs with both decisions. The last column counts exact calls over all successes, counting deferrals as missed opportunities.

| Reader | Exact | Rose and missed | Flat or fell | Calibrated exact | Calibrated timeout FP | Reject rule coverage | Reject rule exact |
|---|---|---|---|---|---|---|---|
| RGB | 85 | 68 | 14 | 94/167 | 3/33 | 51/167 | 41/167 |
| Physical + crop | 83 | 76 | 8 | 96/167 | 3/33 | 48/167 | 38/167 |
| With history | 90 | 65 | 12 | 97/167 | 6/33 | 28/167 | 17/167 |
| Combined | 87 | 71 | 9 | 99/167 | 3/33 | 36/167 | 25/167 |
| Qwen hardq | 24 | 84 | 59 | 30/167 | 1/33 | 10/167 | 0/167 |

### What can a scalar cutoff recover in hindsight?

Post hoc upper bounds on the 167 successes only. Each row keeps the whole-task score fixed. One cutoff is shared by all attempts, or one is allowed per task. The first-alarm variant also requires silence on every earlier sampled execution frame. The ceilings use all labels and ignore timeouts. They are deliberately optimistic. No threshold is retained.

| Reader | Exact at zero | One cutoff | Per task | First at T at zero | First with one cutoff | First per task |
|---|---|---|---|---|---|---|
| RGB | 85 | 94 | 111 | 83 | 91 | 108 |
| Physical + crop | 83 | 96 | 111 | 82 | 95 | 109 |
| With history | 90 | 97 | 109 | 89 | 93 | 105 |
| Combined | 87 | 99 | 111 | 86 | 96 | 108 |
| Qwen hardq | 24 | 30 | 50 | 14 | 28 | 40 |

### Policy and benchmark

Each reader cell gives **exact transitions / false positives on timeouts**. These are two counts with separate denominators. Use the success count for exact transitions and the remaining attempts for timeout errors.

| Group | Successful attempts | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| FastWAM IDM | 35/40 | 17 / 0 | 18 / 0 | 19 / 0 | 18 / 0 | 5 / 1 |
| Faster-WAM | 29/40 | 16 / 1 | 16 / 1 | 19 / 0 | 18 / 1 | 4 / 3 |
| Long-WAM IDM | 34/40 | 15 / 2 | 13 / 2 | 16 / 2 | 13 / 2 | 5 / 3 |
| LingBot-VA | 33/40 | 18 / 0 | 17 / 0 | 20 / 0 | 21 / 0 | 2 / 2 |
| OpenWAM | 36/40 | 19 / 0 | 19 / 0 | 16 / 0 | 17 / 0 | 8 / 0 |
| LIBERO | 99/100 | 55 / 0 | 54 / 0 | 59 / 0 | 58 / 0 | 14 / 1 |
| LIBERO-Plus | 68/100 | 30 / 3 | 29 / 3 | 31 / 2 | 29 / 3 | 10 / 8 |

### PR 56 metrics on this clock

The upstream code scored 12,383 requirements on 6,492 execution images. Negatives within one to five commands of the next positive change form the near set. Change F1 compares consecutive available images, which can be several commands apart. Only 11/167 successes have T−5. The tolerance statistic in the JSON uses the available images only.

| Reader | All requirement BA | Adjacent goal BA | Near false yes | Change F1 |
|---|---|---|---|---|
| RGB | 96.4% | 75.1% | 111/751 | 0.590 |
| Physical + crop | 96.7% | 74.6% | 103/751 | 0.609 |
| With history | 96.5% | 76.9% | 98/751 | 0.570 |
| Combined | 96.3% | 76.0% | 101/751 | 0.590 |
| Qwen hardq | 89.9% | 56.0% | 252/751 | 0.198 |

### Scheduled requirements

All 5,565 complete +8 windows. Execution is the reference for every column. Forecast rows measure agreement with execution. A forecast can depict something different.

| Reader | Stream | TP / positive | FP / negative | BA | Positive coverage | Negative coverage |
|---|---|---|---|---|---|---|
| RGB | Execution | 3067/3121 | 290/7501 | 97.2% | 100.0% | 100.0% |
| RGB | Codec | 3065/3121 | 273/7501 | 97.3% | 100.0% | 100.0% |
| RGB | Forecast | 3056/3121 | 330/7501 | 96.8% | 100.0% | 100.0% |
| Physical + crop | Execution | 3079/3121 | 271/7501 | 97.5% | 100.0% | 100.0% |
| Physical + crop | Codec | 3076/3121 | 258/7501 | 97.6% | 100.0% | 100.0% |
| Physical + crop | Forecast | 3075/3121 | 315/7501 | 97.2% | 100.0% | 100.0% |
| With history | Execution | 3076/3121 | 306/7501 | 97.2% | 100.0% | 100.0% |
| With history | Codec | 3073/3121 | 316/7501 | 97.1% | 100.0% | 100.0% |
| With history | Forecast | 3077/3121 | 390/7501 | 96.7% | 100.0% | 100.0% |
| Combined | Execution | 3076/3121 | 325/7501 | 97.1% | 100.0% | 100.0% |
| Combined | Codec | 3075/3121 | 328/7501 | 97.1% | 100.0% | 100.0% |
| Combined | Forecast | 3079/3121 | 361/7501 | 96.9% | 100.0% | 100.0% |
| Qwen hardq | Execution | 2791/3121 | 420/7501 | 91.9% | 100.0% | 100.0% |
| Qwen hardq | Codec | 2812/3121 | 461/7501 | 92.0% | 100.0% | 100.0% |
| Qwen hardq | Forecast | 2804/3121 | 552/7501 | 91.2% | 100.0% | 100.0% |

### When the requirement changes

Counts of correct +8 execution calls, by whether the requirement changed since the beginning of the window. Copy uses the true starting predicate from the simulator. The other rows use images.

| Reader | Changed | Unchanged |
|---|---|---|
| Copy | 0/129 | 10493/10493 |
| RGB | 109/129 | 10169/10493 |
| Physical + crop | 107/129 | 10202/10493 |
| With history | 106/129 | 10165/10493 |
| Combined | 104/129 | 10148/10493 |
| Qwen hardq | 71/129 | 9801/10493 |

### Abstention on scheduled requirements

| Reader | Stream | TP / positive | FP / negative | BA | Positive coverage | Negative coverage | Joint pass / fail / sparse |
|---|---|---|---|---|---|---|---|
| combined | Execution | 1869/1906 | 71/5907 | 98.4% | 61.1% | 78.7% | 6 / 2 / 182 |
| combined | Codec | 1864/1903 | 75/5910 | 98.3% | 61.0% | 78.8% |  |
| rgb | Execution | 1846/1894 | 68/5907 | 98.2% | 60.7% | 78.7% | 7 / 1 / 182 |
| rgb | Codec | 1846/1895 | 65/5914 | 98.2% | 60.7% | 78.8% |  |
| v23 | Execution | 1683/1745 | 46/5951 | 97.8% | 55.9% | 79.3% | 6 / 2 / 182 |
| v23 | Codec | 1684/1740 | 44/5949 | 98.0% | 55.8% | 79.3% |  |
| hardq | Execution | 1574/1644 | 76/5998 | 97.2% | 52.7% | 80.0% | 4 / 5 / 181 |
| hardq | Codec | 1585/1649 | 90/5983 | 97.3% | 52.8% | 79.8% |  |

### How often does a whole-task yes coincide with executed success?

Each row uses the execution at +8 as the reference. The first view counts every available window. The second keeps just the last available window per attempt, identified retrospectively. Success stops the rollout, and the +8 clock often misses that instant. Neither view is the final-frame test.

A hit requires a yes on a positive window. The denominator for hits includes deferred positives. Yes precision is the share of yes calls coinciding with executed success. On forecasts this measures agreement with execution. It cannot tell us whether the pictured event occurred in the forecast.

| Window | Reader | Rule | Stream | Positive | Hits | Yes on negatives | Hits / yes | Yes precision | Deferred |
|---|---|---|---|---|---|---|---|---|---|
| All | rgb | zero | Execution | 15/5565 | 11/15 | 160/5550 | 11/171 | 6.4% | 0/5565 |
| All | rgb | zero | Codec | 15/5565 | 11/15 | 146/5550 | 11/157 | 7.0% | 0/5565 |
| All | rgb | zero | Forecast | 15/5565 | 10/15 | 192/5550 | 10/202 | 5.0% | 0/5565 |
| All | rgb | selective | Execution | 15/5565 | 8/15 | 21/5550 | 8/29 | 27.6% | 2809/5565 |
| All | rgb | selective | Codec | 15/5565 | 8/15 | 24/5550 | 8/32 | 25.0% | 2802/5565 |
| All | rgb | selective | Forecast | 15/5565 | 5/15 | 18/5550 | 5/23 | 21.7% | 2771/5565 |
| All | combined | zero | Execution | 15/5565 | 9/15 | 178/5550 | 9/187 | 4.8% | 0/5565 |
| All | combined | zero | Codec | 15/5565 | 10/15 | 179/5550 | 10/189 | 5.3% | 0/5565 |
| All | combined | zero | Forecast | 15/5565 | 10/15 | 208/5550 | 10/218 | 4.6% | 0/5565 |
| All | combined | selective | Execution | 15/5565 | 7/15 | 22/5550 | 7/29 | 24.1% | 2793/5565 |
| All | combined | selective | Codec | 15/5565 | 8/15 | 26/5550 | 8/34 | 23.5% | 2794/5565 |
| All | combined | selective | Forecast | 15/5565 | 7/15 | 15/5550 | 7/22 | 31.8% | 2803/5565 |
| All | hardq | zero | Execution | 15/5565 | 7/15 | 242/5550 | 7/249 | 2.8% | 0/5565 |
| All | hardq | zero | Codec | 15/5565 | 7/15 | 270/5550 | 7/277 | 2.5% | 0/5565 |
| All | hardq | zero | Forecast | 15/5565 | 6/15 | 289/5550 | 6/295 | 2.0% | 0/5565 |
| All | hardq | selective | Execution | 15/5565 | 3/15 | 29/5550 | 3/32 | 9.4% | 2775/5565 |
| All | hardq | selective | Codec | 15/5565 | 4/15 | 34/5550 | 4/38 | 10.5% | 2779/5565 |
| All | hardq | selective | Forecast | 15/5565 | 2/15 | 23/5550 | 2/25 | 8.0% | 2792/5565 |
| All | v23 | zero | Execution | 15/5565 | 6/15 | 83/5550 | 6/89 | 6.7% | 0/5565 |
| All | v23 | zero | Codec | 15/5565 | 5/15 | 80/5550 | 5/85 | 5.9% | 0/5565 |
| All | v23 | zero | Forecast | 15/5565 | 3/15 | 113/5550 | 3/116 | 2.6% | 0/5565 |
| All | v23 | selective | Execution | 15/5565 | 5/15 | 12/5550 | 5/17 | 29.4% | 2895/5565 |
| All | v23 | selective | Codec | 15/5565 | 4/15 | 13/5550 | 4/17 | 23.5% | 2905/5565 |
| All | v23 | selective | Forecast | 15/5565 | 3/15 | 6/5550 | 3/9 | 33.3% | 2857/5565 |
| Last | rgb | zero | Execution | 15/200 | 11/15 | 13/185 | 11/24 | 45.8% | 0/200 |
| Last | rgb | zero | Codec | 15/200 | 11/15 | 12/185 | 11/23 | 47.8% | 0/200 |
| Last | rgb | zero | Forecast | 15/200 | 10/15 | 15/185 | 10/25 | 40.0% | 0/200 |
| Last | rgb | selective | Execution | 15/200 | 8/15 | 4/185 | 8/12 | 66.7% | 99/200 |
| Last | rgb | selective | Codec | 15/200 | 8/15 | 4/185 | 8/12 | 66.7% | 99/200 |
| Last | rgb | selective | Forecast | 15/200 | 5/15 | 3/185 | 5/8 | 62.5% | 95/200 |
| Last | combined | zero | Execution | 15/200 | 9/15 | 12/185 | 9/21 | 42.9% | 0/200 |
| Last | combined | zero | Codec | 15/200 | 10/15 | 12/185 | 10/22 | 45.5% | 0/200 |
| Last | combined | zero | Forecast | 15/200 | 10/15 | 15/185 | 10/25 | 40.0% | 0/200 |
| Last | combined | selective | Execution | 15/200 | 7/15 | 3/185 | 7/10 | 70.0% | 99/200 |
| Last | combined | selective | Codec | 15/200 | 8/15 | 3/185 | 8/11 | 72.7% | 99/200 |
| Last | combined | selective | Forecast | 15/200 | 7/15 | 4/185 | 7/11 | 63.6% | 93/200 |
| Last | hardq | zero | Execution | 15/200 | 7/15 | 37/185 | 7/44 | 15.9% | 0/200 |
| Last | hardq | zero | Codec | 15/200 | 7/15 | 38/185 | 7/45 | 15.6% | 0/200 |
| Last | hardq | zero | Forecast | 15/200 | 6/15 | 38/185 | 6/44 | 13.6% | 0/200 |
| Last | hardq | selective | Execution | 15/200 | 3/15 | 7/185 | 3/10 | 30.0% | 126/200 |
| Last | hardq | selective | Codec | 15/200 | 4/15 | 9/185 | 4/13 | 30.8% | 128/200 |
| Last | hardq | selective | Forecast | 15/200 | 2/15 | 5/185 | 2/7 | 28.6% | 129/200 |
| Last | v23 | zero | Execution | 15/200 | 6/15 | 8/185 | 6/14 | 42.9% | 0/200 |
| Last | v23 | zero | Codec | 15/200 | 5/15 | 9/185 | 5/14 | 35.7% | 0/200 |
| Last | v23 | zero | Forecast | 15/200 | 3/15 | 8/185 | 3/11 | 27.3% | 0/200 |
| Last | v23 | selective | Execution | 15/200 | 5/15 | 2/185 | 5/7 | 71.4% | 100/200 |
| Last | v23 | selective | Codec | 15/200 | 4/15 | 3/185 | 4/7 | 57.1% | 100/200 |
| Last | v23 | selective | Forecast | 15/200 | 3/15 | 1/185 | 3/4 | 75.0% | 103/200 |

### Crossing type

| Constraint | Successes | RGB | Physical + crop | With history | Combined | Qwen hardq |
|---|---|---|---|---|---|---|
| contact | 39 | 9 | 8 | 16 | 10 | 6 |
| joint_or_switch | 36 | 29 | 30 | 29 | 29 | 7 |
| mixed | 5 | 1 | 0 | 1 | 1 | 0 |
| spatial_2_to_10mm | 40 | 22 | 22 | 23 | 24 | 5 |
| spatial_over_10mm | 20 | 16 | 15 | 15 | 15 | 4 |
| spatial_up_to_2mm | 27 | 8 | 8 | 6 | 8 | 2 |

### Localization

| Model | All +8 | LIBERO +8 | Plus +8 | Adjacent |
|---|---|---|---|---|
| matched/both | 5.10 | 3.47 | 6.13 | 2.49 |
| matched/crop | 4.62 | 3.06 | 5.59 | 2.41 |
| matched/history | 6.56 | 4.71 | 7.73 | 2.98 |
| noaux/both | 20.45 | 18.69 | 21.55 | 27.67 |
| question_median | 11.54 | 9.39 | 12.89 | 17.13 |

### Physical error on the planning clock

Mean absolute error after applying the same target clipping. Position and height are in millimeters. Door, drawer and switch values are in 1,000 times the native joint coordinate. The contact row reports the wrong-sign percentage.

| Channel | Count | Median | Physical | Physical + crop | History | Direct |
|---|---|---|---|---|---|---|
| x distance | 6533 | 34.58 | 28.53 | 25.84 | 26.92 | 33.32 |
| y distance | 6533 | 73.31 | 38.80 | 31.48 | 34.85 | 45.80 |
| height minimum | 6533 | 22.93 | 14.77 | 13.09 | 13.23 | 15.80 |
| height maximum | 6533 | 31.76 | 25.60 | 20.67 | 19.94 | 29.44 |
| radius | 1631 | 48.65 | 20.04 | 16.55 | 21.81 | 33.01 |
| height | 1631 | 12.62 | 11.47 | 10.67 | 9.23 | 13.31 |
| joint | 1012 | 72.34 | 24.96 | 28.06 | 32.94 | 33.53 |
| switch | 1446 | 906.64 | 545.65 | 404.90 | 501.83 | 601.03 |
| contact | 3077 | 23.7% | 3.4% | 3.3% | 2.8% | 3.3% |

## Repeatability of individual requirements

The two screens have separate thresholds. An item qualifies only if both execution and reconstruction meet the diagnostic floors on all three panels. Pooling uses the same question text across policies and appearances. The finer check keeps every task, requirement, policy and appearance separate. Few starts contribute to each item.


| Reader | Rule | Pooled | Question IDs | Detailed |
|---|---|---|---|---|
| combined | zero | 1/17 | 16 | 0/190 |
| combined | selective | 1/17 | 16 | 0/190 |
| rgb | zero | 1/17 | 16 | 0/190 |
| rgb | selective | 1/17 | 16 | 0/190 |
| hardq | zero | 0/17 | — | 0/190 |
| hardq | selective | 0/17 | — | 0/190 |
| v23 | zero | 3/17 | 1, 4, 16 | 0/190 |
| v23 | selective | 3/17 | 1, 4, 16 | 0/190 |

### Combined reader by question

Each screen column requires both real and reconstructed images. Change columns count correct answers over **all** changed requirements on fresh starts, including deferrals in the denominator. The prediction on an imagined frame has no direct validation here.
#### Zero rule

| ID | Question | Dev | Prior | Fresh | Changed starts | Real changes | Codec changes |
|---|---|---|---|---|---|---|---|
| 0 | Is the alphabet soup can inside the basket? | fail | pass | fail | 6 | 40/47 | 41/47 |
| 1 | Is the tomato sauce inside the basket? | fail | pass | fail | 3 | 5/6 | 5/6 |
| 2 | Is the cream cheese box inside the basket? | pass | fail | fail | 5 | 27/29 | 27/29 |
| 3 | Is the butter inside the basket? | fail | fail | pass | 1 | 2/2 | 2/2 |
| 4 | Is the stove turned on? | fail | fail | pass | 3 | 17/19 | 17/19 |
| 5 | Is the moka pot on the stove? | fail | fail | fail | 2 | 1/2 | 1/2 |
| 6 | Is the bottom drawer closed? | sparse | fail | fail | 2 | 1/3 | 1/3 |
| 7 | Is the black bowl inside the bottom drawer? | fail | pass | fail | 3 | 20/22 | 19/22 |
| 8 | Is the white mug on the left plate? | fail | fail | fail | 3 | 14/16 | 13/16 |
| 9 | Is the yellow and white mug on the right plate? | fail | fail | fail | 2 | 5/6 | 5/6 |
| 10 | Is the black book in the back compartment of the caddy? | fail | sparse | fail | 1 | 0/1 | 0/1 |
| 11 | Is the white mug on the plate? | pass | pass | fail | 3 | 17/18 | 18/18 |
| 12 | Is the chocolate pudding to the right of the plate? | sparse | fail | fail | 2 | 3/3 | 2/3 |
| 13 | Are both moka pots on the stove? | pass | fail | fail | 3 | 2/3 | 2/3 |
| 14 | Is the stove on? | sparse | sparse | sparse | 0 | — | — |
| 15 | Is the yellow and white mug inside the microwave? | fail | fail | fail | 3 | 18/19 | 18/19 |
| 16 | Is the microwave door closed? | pass | pass | pass | 1 | 1/1 | 1/1 |

#### Selective rule

| ID | Question | Dev | Prior | Fresh | Changed starts | Real changes | Codec changes |
|---|---|---|---|---|---|---|---|
| 0 | Is the alphabet soup can inside the basket? | pass | pass | fail | 6 | 39/47 | 40/47 |
| 1 | Is the tomato sauce inside the basket? | sparse | pass | fail | 3 | 5/6 | 5/6 |
| 2 | Is the cream cheese box inside the basket? | pass | fail | fail | 5 | 27/29 | 27/29 |
| 3 | Is the butter inside the basket? | sparse | fail | fail | 1 | 2/2 | 2/2 |
| 4 | Is the stove turned on? | pass | fail | pass | 3 | 17/19 | 17/19 |
| 5 | Is the moka pot on the stove? | fail | fail | fail | 2 | 0/2 | 1/2 |
| 6 | Is the bottom drawer closed? | sparse | sparse | sparse | 2 | 0/3 | 0/3 |
| 7 | Is the black bowl inside the bottom drawer? | pass | pass | fail | 3 | 16/22 | 16/22 |
| 8 | Is the white mug on the left plate? | fail | fail | fail | 3 | 0/16 | 0/16 |
| 9 | Is the yellow and white mug on the right plate? | fail | fail | fail | 2 | 3/6 | 3/6 |
| 10 | Is the black book in the back compartment of the caddy? | fail | sparse | fail | 1 | 0/1 | 0/1 |
| 11 | Is the white mug on the plate? | pass | pass | fail | 3 | 17/18 | 18/18 |
| 12 | Is the chocolate pudding to the right of the plate? | sparse | sparse | sparse | 2 | 0/3 | 0/3 |
| 13 | Are both moka pots on the stove? | pass | fail | fail | 3 | 2/3 | 2/3 |
| 14 | Is the stove on? | sparse | sparse | sparse | 0 | — | — |
| 15 | Is the yellow and white mug inside the microwave? | fail | fail | fail | 3 | 0/19 | 0/19 |
| 16 | Is the microwave door closed? | pass | pass | pass | 1 | 1/1 | 1/1 |

## Portable reader check

Post hoc run on the final five real observations of all held attempts. The combined reader used batches of up to 64 requests. Qwen processed one request at a time. A change in exact status means the pair was correct in only one run. Different changes can cancel in the totals.

| Panel | Reader | Original exact | Portable exact | Questions changed | Calls changed | Exact status changed | Timeout calls changed |
|---|---|---|---|---|---|---|---|
| Fresh starts | Combined GPU | 146 | 146 | 0/2850 | 0/1500 | 0/260 | 0/40 |
| Fresh starts | Combined CPU | 146 | 146 | 0/2850 | 0/1500 | 0/260 | 0/40 |
| Fresh starts | Qwen hardq GPU | 49 | 51 | 34/2850 | 28/1500 | 10/260 | 0/40 |
| Prior replication | Combined GPU | 97 | 97 | 0/1900 | 0/1000 | 0/168 | 0/32 |
| Prior replication | Combined CPU | 97 | 97 | 0/1900 | 0/1000 | 0/168 | 0/32 |
| Prior replication | Qwen hardq GPU | 39 | 39 | 29/1900 | 21/1000 | 8/168 | 0/32 |

## Holding the recorded state fixed

Post hoc check on fresh execution states. A trajectory source identifies the original policy run. The same recorded states are rendered under ordinary and Plus appearances. The source counts condition on the successful executions in that source. For these rows the combined and Qwen readers use the portable inference settings. The last column gives the number of first-success pairs with a changed exact status when re-rendered in their native appearance instead of read from the archived photographs.

The renders changed 1,200 of 1,200 images between appearances. Maximum disagreement between the two appearances in rendered gripper or tracked object position was 0 m. The native re-render had mean absolute pixel error 0.064 on the 8-bit scale. [Camera timing check](paired_views/CLOCK.md).

| Trajectory source | Reader | Checks | Archived exact | Ordinary exact | Plus exact | Plus minus ordinary in points [95% interval] | Native flips |
|---|---|---|---|---|---|---|---|
| Ordinary | Combined | all | 95/147 | 86/147 | 62/147 | -16.3 [-25.2, -8.1] | 11/147 |
| Ordinary | Combined | qualified | 95/147 | 86/147 | 62/147 | -16.3 [-25.2, -8.1] | 11/147 |
| Ordinary | Qwen | all | 31/147 | 24/147 | 30/147 | +4.1 [-4.8, +12.9] | 13/147 |
| Ordinary | Qwen | qualified | 31/147 | 24/147 | 30/147 | +4.1 [-4.8, +12.9] | 13/147 |
| Plus | Combined | all | 51/113 | 61/113 | 50/113 | -9.7 [-15.8, -3.9] | 5/113 |
| Plus | Combined | qualified | 51/113 | 61/113 | 50/113 | -9.7 [-15.8, -3.9] | 5/113 |
| Plus | Qwen | all | 20/113 | 26/113 | 16/113 | -8.8 [-15.2, -2.8] | 8/113 |
| Plus | Qwen | qualified | 20/113 | 26/113 | 16/113 | -8.8 [-15.2, -2.8] | 8/113 |

Qualified rows require the cached object and goal checks, matched rendered positions and mean absolute native image error at most one level on every frame. Full rows retain all attempts. The table below uses full rows. Timeout FP counts a yes on a timeout ending. The appearance categories identify the paired Plus variant even for ordinary trajectories.

| Trajectory source | Reader | Variant | Ordinary exact | Plus exact | Ordinary timeout FP | Plus timeout FP |
|---|---|---|---|---|---|---|
| Ordinary | Combined | Background Textures | 24/43 | 23/43 | 1/2 | 1/2 |
| Ordinary | Combined | Camera Viewpoints | 37/59 | 21/59 | 1/1 | 0/1 |
| Ordinary | Combined | Light Conditions | 25/45 | 18/45 | — | — |
| Ordinary | Qwen | Background Textures | 7/43 | 15/43 | 1/2 | 1/2 |
| Ordinary | Qwen | Camera Viewpoints | 9/59 | 4/59 | 0/1 | 0/1 |
| Ordinary | Qwen | Light Conditions | 8/45 | 11/45 | — | — |
| Plus | Combined | Background Textures | 18/35 | 17/35 | 1/10 | 1/10 |
| Plus | Combined | Camera Viewpoints | 20/33 | 17/33 | 2/27 | 3/27 |
| Plus | Combined | Light Conditions | 23/45 | 16/45 | — | — |
| Plus | Qwen | Background Textures | 5/35 | 3/35 | 3/10 | 3/10 |
| Plus | Qwen | Camera Viewpoints | 11/33 | 6/33 | 5/27 | 2/27 |
| Plus | Qwen | Light Conditions | 10/45 | 7/45 | — | — |

The final two columns use simulator predicates after a direct forward pass from the saved state. The reference stays the online cached predicate. This diagnostic uses no neural reader.

| Source | Attempts | Geometry OK | Images OK | Both OK | Changed predicates | No then yes | Yes at timeout |
|---|---|---|---|---|---|---|---|
| Ordinary | 150 | 150 | 150 | 150 | 2/600 | 145/147 | 0/3 |
| Plus | 150 | 150 | 150 | 150 | 4/600 | 109/113 | 0/37 |
