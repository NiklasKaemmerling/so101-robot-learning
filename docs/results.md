---
icon: lucide/chart-column
---

# Results

What the trained policies did on the robot from 26 to 28 December 2026, what failed, and what is
known about the reasons. How the tests work: [Evaluation](evaluation.md).

## Summary

- **Only SmolVLA built towers.** The expert fine-tune and `noidle_strict` were the only policies that
  completed a tower without help.
- **ACT never placed a cube**, in any of the three variants tested. Four of its eight runs lasted
  only 30 s.
- **No policy is reliable yet.** Towers came in few runs, and the results fell from 26 to 28 December
  for the same policies. The cause is not known.
- **The runs do not support a ranking of the SmolVLA policies.** There are too few, and in many a
  person reached in.

## All runs by policy

| Policy | Runs | Minutes | Runs with a hand | Towers | red | yellow | green | knock over |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA expert fine-tune | 7 | 13.4 | 1 | **6** | 9/13 | 9/9 | 7/8 | 7/7 |
| SmolVLA noidle_strict | 8 | 16.8 | 4 | **6** | 12/14 | 13/13 | 8/12 | 9/9 |
| ACT expert fine-tune | 3 | 4.5 | 0 | **0** | 0/2 | 0/0 | 0/0 | 0/0 |
| ACT noidle | 3 | 1.5 | 2 | **0** | 0/0 | 0/0 | 0/0 | 0/0 |
| ACT noidle_strict | 2 | 4.0 | 0 | **0** | 0/2 | 0/0 | 0/0 | 0/0 |
| SmolVLA noidle | 2 | 2.2 | 1 | **0** | 2/2 | 2/2 | 0/1 | 0/0 |
| SmolVLA noidle_from_s005 | 4 | 7.6 | 1 | **0** | 4/5 | 2/3 | 1/3 | 1/1 |

"Towers" counts only towers without help. The subtask columns show successes / attempts and can
include steps after a person had moved the cubes. A step still running at the end does not count, which
is why the 30 s ACT runs show 0/0.

## What works

- Runs with several towers and no hand in the picture: `noidle_strict` on 26 Dec 11:17 (3 towers),
  expert fine-tune on 26 Dec 11:41 (3) and on 28 Dec 15:23 (2, cube layout 2).
- Once red and yellow stood, these runs went through the whole loop, including knocking the tower over
  and starting again.

## What does not work

**Measured**

- 28 December, guided comparison: in 9 of 14 runs the red cube was not placed, although the gripper
  closed 6 to 21 times in the first 60 s. All four ACT runs are among them.
- The reference run of that day (13:05) built no tower either. `test_policies.py` recommends checking
  the robot first in that case. The comparison was continued.
- In shadow mode, ACT `noidle` gave 302 jumps and 181 goals outside the recorded range in 3583
  commands (first run), and 39 jumps and none outside in 1794 commands (second run).

**Seen in the overhead video** (frames of single runs, not a full review)

- In the failed runs looked at, the arm reaches the area of the cubes but stands beside the red one in
  most frames. Whether it misses or loses the cube has to be checked in the full video.
- 28 Dec 13:14: the yellow cube was put on the X before the red one. The order was wrong, so nothing
  after it could count.

**Noted by the operators**

- `REPLAN` (planning more often) worked badly on this robot. No measurements were kept.

## Why? Not settled

| Possible reason | What the data says |
| --- | --- |
| Camera moved | No sign: the X is at the same place in the first image of all runs. |
| Different light | No sign between the days: similar brightness. One ACT run (26 Dec 10:53) has clearly different colours. |
| Start pose | The wrist started rolled by 5 to 14 degrees on 28 Dec, by 1 to 6 degrees before. Effect unknown. |
| Cube places | Layout 3 has yellow and green close to the rim and gave no tower. The good run used layout 2, where the others failed too. |
| Gripper, motors, calibration | Not checked. |
| ACT itself | Failed on all days. Cause (data, training, 3.3 s between two looks) not examined. |

## Limits of these numbers

- The runs of 26 and 27 December were labeled again with hand detection. Without it they
  showed more towers, because steps done by hand counted. `eval/` in the original recordings still
  has the old labels.
- Settings such as `REPLAN` were not saved for the runs of 26 and 27 December.
- The comparison is incomplete: 13 runs plus the reference run, on 3 of 5 layouts, ACT only on 2.
- SmolVLA `noidle` and ACT `noidle_from_s005` are missing from the comparison; the latter never ran.

## Next steps

1. Check gripper, wrist and calibration, then repeat the reference run until it builds towers again.
2. Only then repeat the comparison, with the same start pose and no hands.
3. Watch `eval/labels.mp4` of the failed runs and write down the reason for each.

## Every run

| Run | Policy | Layout | Minutes | Hands | Towers | red | yellow | green | knock over | collapse | timeout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 26 Dec 10:18 | ACT noidle | - | 0.5 | 1 | 0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 |
| 26 Dec 10:53 | ACT noidle | - | 0.5 | 1 | 0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 |
| 26 Dec 10:57 | ACT noidle | - | 0.5 | 0 | 0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 |
| 26 Dec 11:01 | ACT expert fine-tune | - | 0.5 | 0 | 0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0 |
| 26 Dec 11:07 | SmolVLA noidle | - | 0.4 | 0 | 0 | 1/1 | 1/1 | 0/1 | 0/0 | 1 | 0 |
| 26 Dec 11:09 | SmolVLA noidle | - | 1.8 | 5 | 0 | 1/1 | 1/1 | 0/0 | 0/0 | 0 | 0 |
| 26 Dec 11:14 | SmolVLA expert fine-tune | - | 1.8 | 4 | 1 | 2/2 | 2/2 | 2/2 | 2/2 | 0 | 0 |
| 26 Dec 11:17 | SmolVLA noidle_strict | - | 1.8 | 0 | 3 | 4/4 | 4/4 | 3/3 | 3/3 | 0 | 0 |
| 26 Dec 11:20 | SmolVLA noidle_strict | - | 3.0 | 3 | 1 | 3/3 | 4/4 | 2/3 | 3/3 | 1 | 0 |
| 26 Dec 11:27 | SmolVLA noidle_strict | - | 2.2 | 2 | 1 | 2/2 | 2/2 | 1/3 | 1/1 | 2 | 0 |
| 26 Dec 11:30 | SmolVLA noidle_from_s005 | - | 2.2 | 1 | 0 | 2/2 | 1/1 | 1/1 | 1/1 | 0 | 0 |
| 26 Dec 11:38 | SmolVLA noidle_strict | - | 2.2 | 4 | 1 | 2/2 | 1/1 | 1/1 | 1/1 | 0 | 0 |
| 26 Dec 11:41 | SmolVLA expert fine-tune | - | 2.2 | 0 | 3 | 3/3 | 3/3 | 3/3 | 3/3 | 0 | 0 |
| 27 Dec 13:41 | SmolVLA expert fine-tune | - | 2.2 | 0 | 0 | 0/2 | 0/0 | 0/0 | 0/0 | 0 | 2 |
| 27 Dec 13:44 | SmolVLA noidle_strict | - | 2.2 | 3 | 0 | 0/0 | 1/1 | 1/1 | 1/1 | 0 | 0 |
| 28 Dec 13:05 | SmolVLA expert fine-tune | 1 | 1.8 | 0 | 0 | 1/1 | 1/1 | 0/1 | 0/0 | 0 | 1 |
| 28 Dec 13:14 | SmolVLA expert fine-tune | 1 | 1.8 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 13:17 | SmolVLA noidle_from_s005 | 1 | 1.8 | 0 | 0 | 1/1 | 1/1 | 0/2 | 0/0 | 1 | 1 |
| 28 Dec 15:17 | SmolVLA noidle_strict | 1 | 1.8 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:20 | SmolVLA noidle_strict | 2 | 1.8 | 0 | 0 | 1/1 | 1/1 | 0/1 | 0/0 | 0 | 1 |
| 28 Dec 15:23 | SmolVLA expert fine-tune | 2 | 1.8 | 0 | 2 | 3/3 | 3/3 | 2/2 | 2/2 | 0 | 0 |
| 28 Dec 15:26 | SmolVLA noidle_from_s005 | 2 | 1.8 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:29 | SmolVLA expert fine-tune | 3 | 1.8 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:33 | SmolVLA noidle_strict | 3 | 1.8 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:36 | SmolVLA noidle_from_s005 | 3 | 1.8 | 0 | 0 | 1/1 | 0/1 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:41 | ACT noidle_strict | 1 | 2.0 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:44 | ACT expert fine-tune | 1 | 2.0 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:47 | ACT expert fine-tune | 2 | 2.0 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |
| 28 Dec 15:49 | ACT noidle_strict | 2 | 2.0 | 0 | 0 | 0/1 | 0/0 | 0/0 | 0/0 | 0 | 1 |

The files behind this page are in `results/<recording>/`: `summary.json`, `subtasks.csv` (every
subtask with time, outcome and number of grasps), `test.json` and `settings.json` (28 December only)
and `shadow.json` (shadow mode). Videos and trained policies are not in the repository.
