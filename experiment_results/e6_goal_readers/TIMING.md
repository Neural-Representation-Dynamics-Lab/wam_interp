# What an early answer means

If a detector calls an object placed before it enters the receptacle, the call is wrong at that instant. Two errors with that label can still mean different things. The detector may be responding to an approach just before contact, or to a scene that will never satisfy the requirement. A second question concerns a negative answer just after the simulator first says yes. Both deserve a timeline.

We planned the analyses below before the new collections. We retain the exact labels at the original time points in every primary result. These diagnostics neither grant extra credit nor alter the pass rules.

## How close is the error to a real change?

For each of the 600 new episodes we joined every complete +8 visual query to an independent command log. We checked the simulator answers at the opening and endpoint and the complete list of eligible clocks. At each endpoint we looked back and ahead 1, 2, 4 or 8 executed commands for a change to the opposite answer. We never simulated a continuation beyond a real stop. The main distance is **four commands**, one spacing between scored video frames. We did not include the two exact terminal frames in this calculation unless a frame was independently a regular +8 endpoint.

For each negative endpoint with four subsequent commands observed, we compared how often the condition became true in that period between false alarms and true negatives. We also reversed the conditioning, comparing the proportion of false alarms on negatives about to change with the proportion on the other negatives. For a positive endpoint we asked how often it had been false in the preceding four commands, separately for misses and correct positives.

Follow-up can be missing precisely because the robot succeeds and the simulator stops. For the all-negative endpoint calculation we count each observed transition even if the follow-up is short. An endpoint without an observed transition and fewer than four remaining commands stays unresolved. Lower and upper limits respectively assume none or all of these unresolved calls would see a transition. This is an accounting exercise about missing observations, without extrapolating a new policy.

The two fractions in each difference use the same resampled set of physical starts. There are 10,000 draws of six starts with replacement inside each task. We keep all associated models and appearances together and report the number of draws with both denominators positive. If fewer than 95% qualify we withhold the interval. We make no inference of causation from the gap. The forecast comparison describes disagreement with eventual execution. It cannot distinguish a mislabeled picture from a faithfully read but inaccurate forecast.

### Reading the counts

In [timing-errors.json](numbers/timing-errors.json) each `cubes` entry has 32 integer counts in row-major order. Reshape to 2 × 2 × 2 × 4, with the final axis varying fastest.

| Axis | In order |
|---|---|
| Simulator at +8 | False, true |
| Reader at +8 | False, true |
| Earlier opposite state seen | No, yes |
| Later opposite state | Complete follow-up without a change, complete with a change, truncated with a change, truncated and unresolved |

The three entries in a rate's `high` or `low` array are the event count, eligible count and number of distinct supporting starts. For example, for `imminent`, high denotes false positives and low true negatives. A negative difference is possible. [verify_timeline.py](verify_timeline.py) reconstructs the rates and censoring bounds. It also checks the strict confusion counts against the main results.

## Relationship to the other timing tests

The [exact decision test](METHODS.md) requires a negative just before the successful terminal frame and a positive on that frame. This guards against declaring success throughout the entire reach. The [movement test](PREDICTION.md) exchanges +4 and +8 hand predictions to test whether the **order** of two predicted positions matters. A correct ordering does not establish correct contact or task completion. The model runtime measurements concern inference cost and use a separate clock.

The local analysis plan has SHA-256 `fcace20e58c3c663a888153ca8c57b216af7d9a681a1b0440e1f6caa7687d5c5`.
