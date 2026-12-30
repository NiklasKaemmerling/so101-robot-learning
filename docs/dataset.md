---
icon: lucide/blocks
---

# Dataset

What the recordings for the task `stack_cubes` contain, how good they are as training data, and how to build
the training dataset from them. State: 30 December 2026.

**The task.** An SO-101 robot arm puts a red cube on a mark on the table (the X), a yellow cube on the red one
and a green cube on top. Then it pushes the tower over to the right and starts again. A person steers this arm
(the *follower*) by moving a second arm (the *leader*). Two cameras record: `overhead` looks down on the
table, `wrist` sits on the gripper. A *policy* is a model that learns from these recordings to do the task
alone. Two kinds are planned here, ACT and SmolVLA ([Training](training.md)).

**Words on this page.** A *session* is one recording (s005, s006, ...). An *episode* is a piece of a session
without a break and holds many attempts. A *frame* is one row of data with one image per camera, 30 per
second. A *round* goes from an empty X to the tower and its fall.

**Which version the numbers describe.** The statistics on this page were measured before standstill of 1.5 s
and more was cut out on 30 December. The final dataset is 2.5 minutes shorter: 183.9 minutes, 286 episodes and
331,074 frames ([Build the training dataset](#build-the-training-dataset)).

## Summary

- **Train with all 41 sessions from s005 to s051**: 186.5 minutes, 288 episodes, 1,276 carried cubes. No
  session has to be left out. Damaged images in four sessions are cut out in the final dataset.
- **Build the dataset with `collect.py merge`**, not with `prepare_dataset.py`. The second one would remove
  12.9 minutes of good data, among them the start of 37 of the 39 corrections that were shown on purpose. [The
  commands](#build-the-training-dataset).
- **The demonstrations are good.** 95 % of the grasps work at the first try, 96 % to 99.7 % of the cubes stay
  on the tower, and 93 % of the pushes bring the whole tower down.
- **The later sessions are better than those of 25 December**, which the first policies learned from: a
  transport takes 2.7 to 3.0 s instead of 3.5 s, and 3 % to 7 % instead of 28 % of the grasps are oblique to
  the cube.
- **The area where the cubes land after the push is well covered**: 92 % to 97 % of the cubes land in places
  with at least five recorded grasps.
- **Nothing has to be recorded before the training.** The three main risks that stay: the gripper closes
  beside the cube again and again, the arm starts in a pose that is not in the data, and the policy picks a
  cube by its place instead of its colour. See [Known weaknesses](#known-weaknesses).

These numbers rate the demonstrations. They do not predict how well a policy will work. Only tests on the
robot show that.

## Dataset at a glance

| | As recorded | Used for the training |
| --- | --- | --- |
| Sessions | 41 | 41 |
| Episodes | 122 | 288 |
| Frames | 366,228 | 335,629 |
| Minutes | 203.5 | 186.5 |

17.0 minutes were cut out before, mostly because a hand was in the image. Each cut splits an episode, so there
are more episodes afterwards ([How the data was cleaned](#how-the-data-was-cleaned)).

| Day | Sessions | Minutes | Carried cubes | What is special |
| --- | --- | --- | --- | --- |
| 25 Dec | 9 (s005 to s013) | 49.2 | 310 | data of the first policies, cubes stay where the tower fell |
| 27 Dec | 13 (s015 to s028) | 64.0 | 443 | side lamps, from s025 on cubes shuffled by hand |
| 28 Dec | 16 (s029 to s047) | 62.4 | 442 | daylight, failures and repairs on purpose |
| 29 Dec | 3 (s048 to s051) | 10.9 | 81 | rare places of the cubes |

![Stacked bars, one per session from s005 to s051: minutes used for training and minutes cut out before. All 41 sessions can be used, four of them after a short cut.](assets/dataset/sessions.png)

Three groups are compared on this page: **25 Dec** (49.2 minutes), **later, as they fell** (56.7 minutes, the
cubes stay where the tower fell) and **later, shuffled** (80.6 minutes or 43 %, a person mixes the cubes by
hand after each push).

What the arm does in the 186.5 minutes:

| Phase | Minutes | Share | Usual duration |
| --- | --- | --- | --- |
| Approach: free gripper on its way to the next cube | 42.0 | 23 % | 2.0 s |
| Grasp: from 3 cm before the grasp until the cube is lifted by 1 cm | 33.2 | 18 % | 1.5 s |
| Transport: until 3 cm before the release | 32.2 | 17 % | 1.5 s |
| Place: until the gripper is 3 cm away again | 40.6 | 22 % | 1.9 s |
| Return: free gripper on its way back | 8.5 | 5 % | |
| Knock over | 19.3 | 10 % | 2.7 s |
| Correction of a failure | 5.8 | 3 % | |
| Standstill of 0.5 s or more | 4.9 | 3 % | |

The three colours are balanced: 49.5 minutes with red, 53.0 with yellow and 57.5 with green cubes.

Further below, the time and the smoothness of a *transport* count from the closing to the opening of the jaws.
So they also hold a part of the grasp and of the placing.

### Technical check

62 datasets were checked: the 41 originals and their 21 cleaned copies. The numbers are from the versions used
for training.

| Check | Result | Limit |
| --- | --- | --- |
| Data rows and video images | equal in all 62 datasets, index without holes | equal |
| Joint names, units, image size, camera names, task text | the same in all 62 | the same |
| Images per second | 29.89 to 30.00, jitter 1.1 to 3.5 ms | |
| Longest gap between two rows | 0.29 s | 0.5 s |
| Age of the camera image when the joints are read | 27 to 42 ms (median per session), once 297 ms | 150 ms in 95 % of the frames |
| Same image used twice, because camera and recording run at slightly different speeds | 2.7 % to 3.5 % of the frames, skipped 3.2 % to 4.3 % | |
| Frozen image while the arm moves | at most 0.03 s | 0.5 s |
| Damaged camera images | at 4 moments (s006, s008, s018, s031) | none, so they are cut |
| Largest joint step between two frames | 19.7° (s009) | 30° |
| Joint values outside the calibrated range | none | none |
| Calibration, seen at the height of the grasps | at most 0.6 cm from the usual height | |
| Commands limited to 30° distance (`raw.action_sent` differs from `action`) | 0.1 % of all frames, at most 1.4 % in a session (s011) | |
| Shift of the overhead camera, seen at the X, the front rim and the base of the robot | at most 1.6 pixels | 5 pixels |
| Cameras swapped | none | none |
| Hands on the table | none | none |

A hand is still visible outside the table in the top right corner of the image, on the leader arm: 44 s in 19
sessions. It moves no cubes, so it stays.

## Which sessions are used

The rules and limits were written down before the numbers per session were known.

**Hard reasons** lead to a cut. The whole session is dropped if they touch more than 20 % of it or cannot be
cut out: a hand on the table or over the robot base, damaged images, rows and videos that do not match, images
and joints not in step (limits in the table above), images that freeze for more than 0.5 s, swapped or moved
cameras, another data format, a changed calibration (red cube released more than 1 cm higher or lower, or more
than 1.5 cm beside the usual place), a wrong order that is not repaired, joints out of range.

**Soft reasons** are only named. Three of them drop a session, unless it shows a rare situation: slow
transports (more than 1.2 times the reference), jerky motion (SPARC below -2.15), more than a third of the
grasps oblique, more than 10 % of the cubes lost, unusual actions (MI below 0.8), colour guessed from the
place in more than 60 % of the cases, too dark or too bright, more than 25 % standstill. [What the metrics
mean](#what-the-metrics-mean).

| Session | Role | Light | Minutes | Cubes | First try | Angle | Time | Verdict | Why |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s005 | normal loop | lamp | 5.7 | 38 | 87 % | 9° | 0.81 | use | No fault. 5 failed closings, all corrected. |
| s006 | normal loop | lamp | 5.0 | 30 | 83 % | 12° | 1.03 | **use with cuts** | One damaged image, cut it. 8 failed closings, all corrected. |
| s007 | normal loop | lamp | 5.5 | 32 | 87 % | 26° | 0.98 | use | No fault, but the most oblique grasps of all sessions (58 %). |
| s008 | normal loop | lamp | 3.9 | 29 | 97 % | 12° | 0.86 | **use with cuts** | One damaged image, cut it. 35 % oblique grasps. |
| s009 | normal loop | lamp | 4.5 | 22 | 82 % | 7° | 1.15 | use | No fault. The slowest transports, still inside the limit of 1.2. |
| s010 | normal loop | lamp | 6.0 | 38 | 95 % | 18° | 1.02 | use | No fault, but 46 % oblique grasps and red is let go too high. |
| s011 | normal loop | lamp | 7.5 | 50 | 94 % | 11° | 0.97 | use | No fault. One lost cube and one fallen tower, both repaired. |
| s012 | normal loop | lamp | 4.0 | 32 | 87 % | 13° | 0.79 | use | No fault. One lost cube and one fallen tower, both repaired. |
| s013 | normal loop | lamp | 7.0 | 39 | 87 % | 7° | 0.94 | use | No fault. 8 failed closings, all corrected. |
| s015 | normal loop | lamp | 4.4 | 25 | 100 % | 5° | 1.03 | use | No fault. The first session without oblique grasps. |
| s016 | normal loop | lamp | 5.9 | 33 | 94 % | 3° | 1.09 | use | No fault. 2 failed closings, both corrected. |
| s017 | normal loop | lamp | 6.0 | 33 | 100 % | 4° | 1.06 | use | No fault. Three partly fallen towers, all rebuilt. |
| s018 | normal loop | lamp | 8.4 | 59 | 95 % | 4° | 0.85 | **use with cuts** | One damaged image, cut it. The longest session. |
| s019 | normal loop | lamp | 6.1 | 40 | 98 % | 4° | 0.90 | use | No fault. The place gives the colour away most often here (90 %). |
| s020 | normal loop | lamp | 4.8 | 37 | 100 % | 5° | 0.77 | use | No fault. Every grasp works at the first try. |
| s021 | normal loop | lamp + side lamp | 5.7 | 46 | 100 % | 4° | 0.76 | use | No fault. Every grasp works at the first try. |
| s023 | normal loop | lamp + side lamp | 4.4 | 34 | 97 % | 3° | 0.75 | use | No fault. One cube lost on the way and picked up again. |
| s024 | normal loop | lamp + side lamp | 3.1 | 24 | 100 % | 6° | 0.71 | use | No fault. Every grasp works at the first try. |
| s025 | shuffled by hand | side lamp | 4.8 | 38 | 95 % | 5° | 0.78 | use | Hard shadows from the right. The first shuffled session. |
| s026 | shuffled by hand | side lamp | 3.7 | 25 | 100 % | 11° | 0.84 | use | The most uneven light of all sessions. |
| s027 | shuffled by hand | side lamp | 3.6 | 25 | 96 % | 8° | 0.74 | use | Side lamp from the left, no fault. |
| s028 | shuffled by hand | side lamp | 3.3 | 24 | 79 % | 6° | 0.63 | use | 8 failed closings, all corrected: the most since 27 December. |
| s029 | shuffled by hand | daylight | 3.6 | 25 | 96 % | 8° | 0.75 | use | The strongest colour cast. One cube lost on the way and picked up again. |
| s030 | shuffled by hand | daylight | 5.8 | 37 | 94 % | 7° | 0.73 | use | Daylight and shuffled, no fault. |
| s031 | normal loop | daylight | 5.9 | 47 | 96 % | 5° | 0.63 | **use with cuts** | One damaged image, cut it. The only daylight session without shuffling. |
| s032 | shuffled by hand | daylight | 6.3 | 40 | 98 % | 4° | 0.69 | use | The most hands were cut out here (61 s), none are left. |
| s033 | shuffled by hand | daylight | 4.6 | 30 | 97 % | 8° | 0.72 | use | Daylight and shuffled, no fault. |
| s034 | shuffled by hand | daylight | 4.7 | 31 | 97 % | 6° | 0.78 | use | Daylight. The place says nothing about the colour (14 %). |
| s035 | shuffled by hand | daylight | 3.6 | 25 | 92 % | 3° | 0.66 | use | Daylight. One cube lost on the way and picked up again. |
| s036 | wrong cube on the X, repaired | lamp | 4.1 | 36 | 100 % | 5° | 0.66 | use | 8 repairs of a wrong cube on the X, the main source for this. |
| s038 | misgrips and corrections | lamp | 4.1 | 27 | 100 % | 8° | 0.70 | use | 6 misgrips on purpose, each with its correction. |
| s039 | misgrips and corrections | lamp | 2.7 | 19 | - | 8° | 0.63 | use | 18 misgrips on purpose with correction, one wrong tower repaired. |
| s040 | wrong towers taken apart | lamp | 3.5 | 33 | 100 % | 4° | 0.65 | use | 7 wrong towers are taken apart, 5 of them rebuilt before the piece ends. |
| s041 | misgrips and corrections | lamp | 2.3 | 15 | - | 5° | 0.72 | use | 15 misgrips on purpose, each with its correction. |
| s042 | cubes close together, back right | lamp | 2.0 | 15 | 100 % | 5° | 0.71 | use | Cubes close together at the back right, no fault. |
| s043 | crooked towers repaired | lamp | 3.8 | 25 | 100 % | 5° | 0.71 | use | 9 crooked towers are put right, the only source for this. |
| s045 | tower falls only partly | lamp | 2.2 | 17 | 100 % | 8° | 0.79 | use | 6 of 8 pushes leave one or two cubes standing. The tower is completed again. |
| s047 | cubes at the rim | lamp | 3.2 | 20 | 100 % | 9° | 0.76 | use | Cubes at the rim. A recording gap lies in a part that was cut out. |
| s048 | cubes between X and robot | lamp | 4.9 | 36 | 100 % | 4° | 0.75 | use | Cubes between X and robot. 2 repairs of a wrong cube on the X. |
| s049 | cubes stacked at the start | lamp | 2.6 | 21 | 100 % | 3° | 0.70 | use | Cubes lie on each other at the start. 2 repairs. |
| s051 | red far away, green near | lamp | 3.4 | 24 | 100 % | 9° | 0.73 | use | Red far away, green near. A hand over the robot base was cut out. |

*Cubes*: carried cubes. *First try*: grasps that work without a failed closing before ("-" in s039 and s041,
where almost every grasp follows a misgrip on purpose). *Angle*: usual (median) angle between gripper and
cube, 0° is best. *Time*: duration of a transport against s005 to s017, below 1 is faster. *No fault*: no hard
reason was found. All values per session, also the technical ones, are in `results/dataset/sessions.csv`.

The cuts in detail:

| Session | Episode | Seconds | Reason |
| --- | --- | --- | --- |
| s006 | 0 | 71.3 to 71.4 | damaged image of the wrist camera |
| s008 | 1 | 69.5 to 69.6 | damaged images of both cameras |
| s018 | 0 | 30.3 to 30.4 | damaged images of both cameras |
| s031 | 0 | 57.5 to 57.6 | damaged image of the overhead camera |

Notes:

- **Not used:** s001 to s004, the first try-outs. Their transports take 1.3 to 2.5 times as long as the
  reference and are jerky (SPARC -2.7 to -2.3).
- **No data:** s014, s022, s037, s046 and s050 stopped before an episode was saved. s044 was a short recording
  that was discarded.
- **s007, s009 and s010 reach a limit, but stay.** The red cube is released 1.2 to 2.2 cm above the table
  there, in the usual session at 0.2 cm. The limit was meant to find a changed calibration. The heights of
  their grasps are normal and the images show the cube falling the last bit. So it is a habit of that day and
  counts as a soft reason. This was decided after the numbers were known.
- **`check_quality.py` marks s036, s040, s043 and s047 with `CHECK`.** These are false alarms: cubes that were
  taken off a wrong tower on purpose count as lost, and the gap of 0.54 s in s047 lies in a part that was cut
  out.

### Do the sessions of 25 December help?

They are slower and their grasps are more oblique than those of the later sessions
([numbers](#motion-grasping-and-placing)). Whether they help or harm a policy cannot be decided without a
training.

| For them | Against them |
| --- | --- |
| 26 % of all minutes | 28 % of the grasps are oblique, later 3 % to 7 % |
| 32 of the 53 corrections after a failed grasp by accident | 89 % of the grasps work at the first try, later 97 % to 98 % |
| 80 of the 183 cases in which the next round starts right after the push | the place of a cube gives its colour away |
| in the same situation the movement is almost as large as later (0.94 times) | they add nothing that the later sessions do not show (test below) |

In a test without a training, the movements of the later sessions were predicted from the ten most similar
moments in other sessions. The later sessions alone explain 49.3 % of the movement, with 25 December added it
is 49.0 % (difference -0.3 points, 95 % interval -0.9 to 0.4). The predicted angle between gripper and cube
gets worse, from 3.6° to 4.5°.

**Decision:** use all 41 sessions in the first training, all with the same weight. If there is money for a
second one, the smallest useful comparison is the same training with the same number of steps, but without
s005 to s013 (32 sessions, 137.3 minutes).

### Sessions for validation

For the one training, use all sessions. To compare trainings, hold out whole sessions, because frames of one
session resemble each other too much:

| Session | Minutes | Covers |
| --- | --- | --- |
| s021 | 5.7 | normal loop, lamp |
| s027 | 3.6 | shuffled, side lamp from the left |
| s033 | 4.6 | shuffled, daylight |
| s041 | 2.3 | misgrips and corrections |

Together these are 16.1 minutes, 39 episodes and 9 % of the minutes. s036, s040 and s043 are not in the list,
because almost no other session shows their situation. LeRobot can only hold out the last episodes of a
dataset (`--dataset.eval_split`), so these four have to be merged last: `collect.py merge --dry-run` prints
the command in which the order can be changed. The validation loss shows whether a training goes wrong. It is
a poor guide to the best checkpoint ([robomimic](https://arxiv.org/abs/2108.03298)), only tests on the robot
are a good one.

### Is it enough data?

Probably, for this table and these cubes. Common advice is about 50 episodes for one task: the [ACT
paper](https://arxiv.org/abs/2304.13705) used 50 demonstrations (10 to 20 minutes) for almost every task, the
[SmolVLA guide](https://huggingface.co/docs/lerobot/smolvla) and the [LeRobot
guide](https://huggingface.co/docs/lerobot/il_robots) recommend about 50 episodes with 10 per place of the
object. Here are 186.5 minutes with 369 finished rounds and 1,210 grasps from the table. The advice is about
shorter tasks with few places, so it does not prove that the amount is enough here. There is only one table,
one set of cubes and one camera position. Nothing in the data lets a policy cope with others.

## How the data is cleaned and built

### How the data was cleaned

`scripts/dataset/clean_session.py` wrote a cleaned copy of 21 sessions to `data/stack_cubes/cleaned/`. The
originals stay untouched. 17.0 minutes are missing in the copies:

- **Hands.** A hand is visible in 8.8 minutes, because a person shuffles the cubes. 0.5 s before and after are
  cut as well.
- **The way into the misgrips** that were shown on purpose (s039, s041, in s038 chosen by hand). The copy
  starts while the gripper is still closed beside the cube, about 1 s before it opens. So a policy learns the
  correction and not the failure.
- **Other places chosen by hand** (s039, s040, s051), for example fingers over the robot base in s051.
- **Pieces shorter than 2 s** between two cuts.

The minutes and the reason per session are in `sessions.csv` (`cut_minutes`, `cut_reason`).

The hand detection does not see hands over the robot base (top centre of the image). This blind spot was
checked separately: 48 images with the most skin colour there, and random images of all 41 sessions. No hand
was found in the versions used.

### Build the training dataset

Built on 30 December as `data/stack_cubes_all`:

```bash
# 1. cut out long standstill and damaged images (writes copies, the originals stay)
clean="uv run python scripts/dataset/clean_session.py stack_cubes --still 1.5 --overwrite"
$clean -s s006 s008 s010 s011 s015 s016 s017 s018 s019 s020 s021 s023 s026 \
  s028 s029 s030 s031 s032 s033 s034 s035 s036 s043 s045 s047 s048
$clean -s s038 --cut 0:10.5-12.9 0:22-24.4 0:58.8-61.2 0:79-80.9 1:69.6-71.6 2:40-45.4
$clean -s s039 --misgrips --cut 0:10.4-22.9
$clean -s s040 --cut 0:90-94.1 1:6.4-11.7
$clean -s s051 --cut 1:72-75.8 1:105-114.2

# 2. merge all sessions, cleaned copies first
uv run python scripts/recording/collect.py merge stack_cubes --exclude s001 s002 s003 s004

# 3. move the result to the place where the training scripts look for it
mv "$(ls -d data/stack_cubes/merged/stack_cubes_* | tail -1)" data/stack_cubes_all
```

The result has 286 episodes, 331,074 frames and 183.9 minutes. 2.5 minutes of standstill are gone, and two
short episodes of s032 that showed nothing else.

**Why 1.5 s.** From this length on, almost only the folded arm stands still, mostly at the start or end of an
episode. Shorter pauses are part of the task: holding a cube, letting it go, the closed gripper beside the
cube before a correction. 0.1 s stays on each side of a cut.

**Not for s041.** The script measures standstill in the original. In s041 it would remove the closed gripper
beside the cube in 8 of the 15 corrections. s027, s042 and s049 are left out because they would lose at most
0.5 s.

Copy `data/stack_cubes_all` to the computer with the GPU and start the training there:

```bash
scripts/training/train_smolvla.sh stack_cubes_all --save_freq=5000
scripts/training/train_act.sh stack_cubes_all
```

Good to know:

- **The commands were run** in a separate copy of the project, and the result was taken over. They take about 25
  minutes and the result needs 5.9 GB. Joint data and commands of all sessions and 160 compared images are
  identical to the sources. ACT ran 3 steps on it on a CPU. SmolVLA ran 2 steps on an earlier version without
  the standstill cut. A full training on a GPU was not tested.
- **Do not run them while recording.** Cutting encodes videos and needs most of the processor.
- **Remove an older `data/stack_cubes_all` first.** Otherwise step 3 moves the new dataset into the old
  folder.
- **The `raw.*` columns do no harm.** LeRobot uses `observation.state`, `action` and the two cameras and
  ignores the rest.
- **`--save_freq=5000`** matters for SmolVLA. LeRobot saves every 20,000 steps, and this script stops after
  20,000. Without the option there is only one checkpoint (saved state of the policy) and nothing to compare.
- **The steps in the scripts were chosen for less data.** They show every frame 3.8 times (SmolVLA) and 2.4
  times (ACT). With the data of 25 December alone it was 14 and 9 times. More steps may help, for example
  `--steps=40000 --policy.scheduler_decay_steps=40000` for SmolVLA. This is an estimate, not a result. Without
  the second option the learning rate reaches its lowest value after 30,000 steps, and the rest changes
  little.

### Why not `prepare_dataset.py`

`scripts/dataset/prepare_dataset.py` built the datasets of the first policies. It cuts the last 10 s of each
session and the first second of each later episode, drops frames without motion and encodes the videos again.
What it would do to the 41 sessions, computed from the joint data:

| Variant | Minutes left | Trimmed | Without motion | Jumps in time | ACT blocks over a jump | SmolVLA blocks over a jump |
| --- | --- | --- | --- | --- | --- | --- |
| `collect.py merge` | 186.5 | 0 | 0 | 0 | 0 % | 0 % |
| Default values | 173.6 | 10.9 | 2.0 | 384 | 10 % | 5 % |
| `--trim-start 0 --trim-end 0 --idle-threshold 0` | 186.5 | 0 | 0 | 0 | 0 % | 0 % |
| `--trim-start 0 --trim-end 0` (threshold 0.2) | 182.7 | 0 | 3.8 | 456 | 10 % | 5 % |
| `--trim-start 0 --trim-end 0 --idle-threshold 1.0` | 177.9 | 0 | 8.6 | 1,700 | 36 % | 20 % |

A *block* is the series of actions that a policy predicts at once: 100 for ACT (3.3 s), 50 for SmolVLA (1.7
s).

![Bars with the minutes per phase that prepare_dataset.py keeps, cuts at the start or end, and drops as standstill. The default values drop 12.9 of 186.5 minutes, most of them from the approach.](assets/dataset/prepare.png)

- **The fixed cuts remove good data.** They hit the approach (4.4 minutes), the push (2.0), the placing (1.5)
  and the transport (1.0). In the cleaned copies every piece is a new episode, so its first second is lost.
  That is the start of 37 of the 39 corrections on purpose. The gripper is closed beside the cube for 52 s in
  total, 18 s would stay.
- **The reason for the cuts is gone.** Until s016 the arm paused for 1.0 to 1.7 s while a segment was saved,
  and in 14 of 22 cases it then had to catch up with the leader (2.8 s in total). Since s017 the pause is at
  most 0.04 s, and the arm had to catch up in only 2 of 59 cases. The last 10 s were cut because recordings
  stopped after a failure. None of the 41 sessions ends with a failure by accident.
- **The filter for frames without motion removes useful waiting**, mostly at the end of the approach and while
  placing: 2.4 and 0.6 minutes with the threshold 0.2, 3.4 and 3.3 with 1.0. Waiting until a cube stands
  before opening the gripper is part of the task. There is little to gain, because only 2.6 % of the frames
  are standstill.
- **The joint positions hardly jump** where frames are missing (at most 0.2° with 0.2, 1.5° with 1.0), but the
  time does: a block that crosses the gap shows a faster movement than was recorded.
- **It stops with an error on the copy of s032**, where two short episodes contain only standstill. It also
  does not know the cleaned copies and does not check for hands.

At the end of an episode there is no full block left: 8.5 % of the frames for ACT, 4.2 % for SmolVLA. LeRobot
fills such blocks up and ignores the filled part in the loss, so nothing has to be done.

### Proposed changes to the scripts

None is needed for the commands above.

- `collect.py merge --name <name>`: write directly to `data/<name>`, so that step 3 is not needed.
- `clean_session.py`: also write a copy if only damaged images were found. Now this needs `--still`.
- `prepare_dataset.py`: skip episodes without motion, or remove the script.

## Demonstration quality

All numbers are about the versions used for training. *n* is the number of cases. Square brackets hold the 95
% interval, computed by drawing whole sessions (bootstrap, 2000 draws). Failures shown on purpose are counted
separately.

### Success of the steps

| Step | Success | n | 95 % interval |
| --- | --- | --- | --- |
| Grasp at the first try | 95.3 % | 1,223 | [93.5, 96.9] % |
| Red stays on the X | 99.7 % | 378 | [99.2, 100.0] % |
| Yellow stays on red | 97.4 % | 419 | [95.8, 98.9] % |
| Green stays on yellow | 96.0 % | 428 | [94.2, 97.7] % |
| Push brings the whole tower down | 93.4 % | 393 | [90.7, 95.7] % |
| Whole round without any fault | 78.2 % | 285 | [71.1, 84.5] % |

- *n* is smaller than the 1,276 carried cubes, because failures on purpose, cubes that are put aside on
  purpose and transports that a cut interrupts do not count.
- The gripper closes 1.05 times per grasp. 6 of 1,226 cubes are lost on the way (0.5 %), 23 of 1,219 fall off
  the tower again (1.9 %).
- 425 towers were built, 2.3 per minute. A round takes 25.4 s (half of them 22.8 to 30.1 s, n = 154 rounds
  without a pause for shuffling).

### Corrections

| Failure | n | Solved | of these without another failure on the way | Usual duration |
| --- | --- | --- | --- | --- |
| Failed grasp by accident | 53 | 53 | 46 | 2.9 s |
| Failed grasp **on purpose** (s038, s039, s041) | 39 | 39 | 39 | 3.8 s |
| Tower falls partly while building, by accident | 25 | 24 | 24 | 7.0 s |
| Tower falls partly while building, **on purpose** (s045) | 1 | 1 | 1 | 13.5 s |
| Cube lost on the way by accident | 6 | 6 | 5 | 6.0 s |
| Wrong or crooked tower **on purpose** (s036, s039, s040, s043, s048, s049) | 29 | 27 | 27 | 9.5 s |

Not solved means that the recording or the piece ends before. Pushes that leave cubes standing are not in this
table: 26 of 393 by accident, and 6 of 8 on purpose in s045, where the tower is then completed again. The
failed grasps by accident come from 65 failed closings. Only 7 of them failed more than once in a row, at most
4 times.

### Motion, grasping and placing

Medians. "All" also shows the range of the middle half of the cases. The last column is the difference between
the later sessions and 25 December. It counts as proven if its interval does not contain 0.

| Metric | All | n | 25 Dec | Later, as they fell | Later, shuffled | Later minus 25 Dec |
| --- | --- | --- | --- | --- | --- | --- |
| Transport, jaws closed until open | 3.0 s (2.5 to 3.5) | 1,243 | 3.5 s | 3.0 s | 2.7 s | -0.6 [-0.9, -0.3] |
| SPARC | -1.89 (-2.03 to -1.77) | 1,243 | -1.94 | -1.92 | -1.82 | 0.07 [0.01, 0.13] |
| LDLJ | -10.9 (-11.8 to -10.2) | 1,243 | -11.7 | -11.2 | -10.4 | 0.9 [0.5, 1.3] |
| Speed peaks per transport | 4 (3 to 5) | 1,243 | 5 | 4 | 3 | -1 [-1, 0] |
| Peak speed | 31 cm/s (26 to 37) | 1,243 | 31 cm/s | 28 cm/s | 33 cm/s | -1 [-5, 4] |
| Peak acceleration | 177 cm/s² (148 to 207) | 1,243 | 179 cm/s² | 159 cm/s² | 188 cm/s² | -3 [-37, 31] |
| Path efficiency of the transport | 0.47 (0.38 to 0.55) | 1,243 | 0.42 | 0.46 | 0.50 | 0.07 [0.03, 0.09] |
| Path efficiency of the approach | 0.51 (0.38 to 0.62) | 1,235 | 0.49 | 0.50 | 0.55 | 0.04 [0.00, 0.07] |
| Approach | 2.0 s (1.6 to 2.7) | 1,262 | 2.0 s | 2.0 s | 2.1 s | 0.1 [-0.1, 0.3] |
| Hesitation before the grasp | 0.13 s (0.00 to 0.37) | 1,262 | 0.13 s | 0.10 s | 0.13 s | -0.03 [-0.17, 0.07] |
| Grasp | 1.5 s (1.2 to 1.8) | 1,262 | 1.6 s | 1.5 s | 1.4 s | -0.2 [-0.4, 0.1] |
| Angle to the cube | 5.7° (2.6 to 11.4) | 925 | 11.1° | 4.5° | 5.5° | -5.9 [-8.4, -3.9] |
| Place | 1.9 s (1.5 to 2.4) | 1,257 | 2.3 s | 2.0 s | 1.7 s | -0.5 [-1.0, -0.1] |
| Red: distance to the X | 0.5 cm (0.3 to 0.7) | 368 | 0.5 cm | 0.4 cm | 0.5 cm | -0.1 [-0.3, 0.0] |
| Red: release height | 0.4 cm (-0.1 to 0.8) | 377 | 1.1 cm | 0.2 cm | 0.1 cm | -1.0 [-1.2, -0.6] |
| Yellow: offset to red | 0.3 cm (0.2 to 0.5) | 361 | 0.4 cm | 0.3 cm | 0.3 cm | -0.1 [-0.1, 0.0] |
| Green: offset to yellow | 0.4 cm (0.3 to 0.6) | 370 | 0.5 cm | 0.4 cm | 0.4 cm | 0.0 [-0.1, 0.1] |
| Lean of the tower | 6.1° (4.0 to 8.5) | 341 | 6.6° | 6.2° | 5.6° | -0.7 [-1.8, 1.3] |
| Oblique grasps (above 20°) | 11 % [7, 15] % | 925 | 28 % [21, 36] % | 3 % [0, 6] % | 7 % [5, 10] % | |
| Straight grasps (below 10°) | 71 % [65, 76] % | 925 | 47 % [40, 54] % | 81 % [76, 87] % | 75 % [69, 80] % | |

![Four charts with one marker per session: time per transport, smoothness, angle between gripper and cube, path efficiency. The sessions since 27 December are quicker, smoother and grasp straighter.](assets/dataset/motion-quality.png)

- Since 27 December the arm is quicker, smoother and more direct, and the gripper is better aligned with the
  cube. No difference is proven for the approach time, the grasp time and the peak speed.
- **Operators.** According to [Training](training.md), the most experienced operator recorded s005, s008 and
  s012. These three are quicker than the other six sessions of 25 December (time 0.79 to 0.86 instead of 0.94
  to 1.15) and smoother (SPARC -1.89 to -1.84 instead of -2.05 to -1.94). Their grasps are not straighter: 9
  to 13° instead of 7 to 26°.
- The jaws close near the middle of the cube: 0.0 cm off along the jaws (middle half -0.5 to 0.5), 0.1 cm to
  the side (-0.3 to 0.4) and 0.0 cm in height (-0.5 to 0.4). They are open at 29 % before and hold the cube at
  14 %.
- The push goes to the right, 7° toward the robot, with up to 35 cm/s.
- Only 4.7 % of the grasps come after 1 s or more of hesitation (25 Dec 9.1 %).

### Control

How well the follower follows the leader. The leader closes further than a cube allows, so frames with a cube
in the gripper are left out for the gripper.

| Joint | Usual error | 95 % of the frames below | Delay |
| --- | --- | --- | --- |
| `shoulder_pan` | 0.4° | 6.0° | 115 ms |
| `shoulder_lift` | 1.8° | 12.2° | 137 ms |
| `elbow_flex` | 2.3° | 8.1° | 115 ms |
| `wrist_flex` | 0.4° | 5.6° | 108 ms |
| `wrist_roll` | 0.9° | 5.9° | 120 ms |
| `gripper` | 0.1 % | 4.8 % | 121 ms |

The error is the difference between `action` and `observation.state`, in degrees (gripper: % of the opening).
`shoulder_lift` and `elbow_flex` carry the weight of the arm, so they lag behind the most. The joints are
close to their limit (less than 5°) only in the rest pose: 3.5 % of the frames for `elbow_flex`, 2.8 % for
`shoulder_lift`.

### Same situation, same action?

A policy learns badly if the same situation is followed by different actions.

- **Consistent with the other sessions.** The mutual information (MI) between situation and action is 1.16 to
  2.07 per session, above the limit of 0.8 everywhere.
- **Half of the movement is predictable.** The ten most similar moments in other sessions explain 48 % of the
  movement in the next second if joints and place of the cube are known, and 38 % from the joints alone.
- **Often there are two ways.** In 28 % of the situations the actions form two groups (0.2 % by chance), most
  often while grasping (36 %) and approaching (35 %). ACT and SmolVLA can represent several ways, but a policy
  can hesitate between them.
- **Few outliers.** Only 0.1 % of the frames lie in places (cells of 5 cm) that a single session visited.

### What the metrics mean

| Metric | Definition | Unit | Better | Source |
| --- | --- | --- | --- | --- |
| First try, closings per grasp | a grasp counts as first try if no failed closing and no loss of this cube came before | %, number | higher, lower | own, success per step as in the [ACT paper](https://arxiv.org/abs/2304.13705) |
| Stays on the tower | cube is put on the X or the tower and still stands there when the next step begins | % | higher | own |
| Whole tower down | no cube stands on the X after the push | % | higher | own |
| Time of a transport, a round, a correction | closing to opening of the jaws; one push to the next; failure until solved | s | lower | own, completion time is common |
| SPARC | length of the curve of the speed spectrum: a smooth movement has a short one | none | closer to 0 | [Balasubramanian et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4674971) |
| LDLJ | logarithm of the jerk (change of acceleration), made independent of size and duration | none | closer to 0 | same, [Hogan and Sternad 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC3470860) |
| Speed peaks | number of peaks in the speed of a transport: stop and go | number | lower | same |
| Peak speed, peak acceleration | highest values of the gripper during a transport | cm/s, cm/s² | neither | common |
| Path efficiency | straight distance divided by the path. A transport has to go up and down, so 1 is impossible | 0 to 1 | higher | [Chan et al. 2026](https://arxiv.org/abs/2606.15021) |
| Hesitation | time below 1 cm/s within the last 3 s before the jaws close | s | lower | own |
| Standstill | gripper and joints do not move for 0.5 s or more | % | lower | own, `check_quality.py` |
| Angle to the cube, oblique | angle between jaws and the closest side of the cube (0° to 45°), oblique is above 20° | °, % | lower | own |
| Offset at the grasp | distance from the middle between the jaws to the middle of the cube, also in height | cm | closer to 0 | own |
| Offset at the release | distance to the X or to the cube below | cm | lower | own |
| Release height | height of the red cube above the table when the jaws open | cm | closer to 0 | own |
| Lean of the tower | angle between the line from red to green and the vertical | ° | lower | own |
| Error and delay | follower against leader; the delay is the shift at which their speeds match best | °, ms | lower | common for control |
| MI | how much the situation tells about the next second of actions | none | higher | [DemInf](https://arxiv.org/abs/2502.08623), `check_quality.py` |
| Predictable movement | share of the movement that similar moments in other sessions explain | % | higher | own, after [action consistency](https://arxiv.org/abs/2306.02437) |
| Two groups | bimodality coefficient above 5/9 | % | lower | [Pfister et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3791391) |
| Colour from place | share of cubes whose colour the 15 closest starts in other sessions guess right | % | close to 33 % | own, after [shortcut learning](https://arxiv.org/abs/2508.06426) |

SPARC, LDLJ and the like rate the quality of a demonstration. They do not reliably predict the success of a
policy.

## Start positions

The start position is the place of a cube right before it is grasped: 1,210 cases (369 red, 418 yellow, 423
green). 91 % were measured in the overhead image, the rest comes from the gripper because the arm hides the
cube.

### Where the cubes lie

![Six maps of the table, one per colour, on top 25 December, below all sessions. Every dot is a start position, darker cells have more of them. The X, the direction of the push and the cubes of the test layouts are marked. All sessions together reach many more places than 25 December.](assets/dataset/start-positions.png)

| | All (n = 1,210) | 25 Dec (305) | Later, as they fell (389) | Later, shuffled (516) |
| --- | --- | --- | --- | --- |
| Right of the X | 83 % | 93 % | 98 % | 65 % |
| Behind the X, on the side of the robot | 57 % | 58 % | 57 % | 56 % |
| Distance to the X (median) | 14.2 cm | 14.3 cm | 12.8 cm | 15.9 cm |
| Distance to the next cube (median) | 7.3 cm | 6.5 cm | 5.7 cm | 11.0 cm |

The table was divided into cells of 2.5 cm. Five or more grasps in a cell are enough, one to four are thin. A
cell counts as within reach if it lies on the table and inside the outline of all recorded grasps:

| Area within reach | Cells | Enough | Thin | Empty | Empty on 25 Dec |
| --- | --- | --- | --- | --- | --- |
| Right of the X | 138 | 65 | 53 | 20 | 70 |
| Whole table | 282 | 76 | 143 | 63 | 196 |

Few grasps left of the X are not a problem, because the tower always falls to the right. The cubes are turned
in all directions: each quarter of the possible angles has 22 % to 28 % of the cases (n = 886).

### Colour or place?

The first policies seemed to choose a cube by its place rather than its colour. The data invites this: if the
cubes stay where the tower fell, red lies next to the X, then yellow, then green in 85 % of the rounds.

How often can the colour be guessed from the place alone? The guess comes from the 15 closest starts in other
sessions. Chance is 33 %.

| Data | Colour guessed right | n | 95 % interval |
| --- | --- | --- | --- |
| Shuffled by hand | 36 % | 516 | [32, 40] % |
| As they fell | 71 % | 694 | [66, 75] % |
| All together | 54 % | 1,210 | [47, 60] % |

Shuffling works: the six possible orders, from the cube next to the X to the one furthest away, are about
equally common then (13 % to 23 %). But the mix of all sessions still favours the place. This stays a
[weakness](#known-weaknesses).

### Quality by place

![Four maps of the table with cells of 5 cm: share of failed first closings, angle to the cube, time until the cube is lifted and path efficiency of the approach. Cells with fewer than five cases are hatched. Grasps get worse toward the right rim.](assets/dataset/start-quality.png)

| Place and colour | n | First try | Angle | Oblique | Time until lifted | Path efficiency of the approach |
| --- | --- | --- | --- | --- | --- | --- |
| Right, up to 10 cm from the X, red | 156 | 97 % | 5.3° | 12 % | 3.1 s | 0.43 |
| Right, up to 10 cm from the X, yellow | 73 | 96 % | 6.9° | 6 % | 3.1 s | 0.41 |
| Right, up to 10 cm from the X, green | 43 | 95 % | 4.1° | 3 % | 3.2 s | 0.40 |
| Right, 10 to 20 cm, red | 105 | 92 % | 5.5° | 11 % | 4.2 s | 0.34 |
| Right, 10 to 20 cm, yellow | 215 | 96 % | 6.0° | 11 % | 3.3 s | 0.52 |
| Right, 10 to 20 cm, green | 161 | 97 % | 5.5° | 7 % | 3.7 s | 0.52 |
| Right, more than 20 cm, red | 56 | 98 % | 7.8° | 7 % | 4.9 s | 0.64 |
| Right, more than 20 cm, yellow | 51 | 98 % | 8.8° | 17 % | 3.8 s | 0.61 |
| Right, more than 20 cm, green | 140 | 91 % | 7.7° | 19 % | 4.2 s | 0.59 |
| Left of the X, red | 52 | 96 % | 5.2° | 9 % | 4.8 s | 0.50 |
| Left of the X, yellow | 79 | 94 % | 5.8° | 10 % | 3.3 s | 0.51 |
| Left of the X, green | 79 | 96 % | 5.5° | 13 % | 3.5 s | 0.55 |

Grasps less than 3 cm from the rim are the weakest: 88 % at the first try, 22 % oblique. At the right rim this
comes mainly from 25 December: 75 % at the first try (n = 32), later 94 % (shuffled, n = 52) and 100 % (as
they fell, n = 31). The map uses cells of 5 cm, because only 76 of the 282 small cells have five or more
cases. The values per cell and colour are in `metrics.json` (`starts/zones`).

### Compared with real operation

**Where the cubes land after a push** (n = 369, 338 and 286):

| Cube | Distance to the right of the X | Lands in cells with enough grasps | Less than 3 cm from the rim |
| --- | --- | --- | --- |
| red | 8.7 cm (6.7 to 10.3) | 97 % | 0 % |
| yellow | 13.1 cm (11.2 to 14.7) | 96 % | 1 % |
| green | 20.4 cm (17.3 to 22.4) | 92 % | 28 % |

**The cube layouts of the policy tests on 28 December.** Counted are the recorded grasps that start less than
3 cm from the place of the cube, first on 25 December (the data of these policies), then in all sessions:

| Layout | Cube | Grasps, any colour | Grasps, same colour |
| --- | --- | --- | --- |
| 1 | red | 38 → 127 | 25 → 83 |
| 1 | yellow | 32 → 75 | 20 → 43 |
| 1 | green | 1 → 12 | 0 → 4 |
| 2 | red | 27 → 71 | 5 → 9 |
| 2 | yellow | 27 → 60 | 12 → 18 |
| 2 | green | 1 → 14 | 0 → 8 |
| 3 | red | 15 → 41 | 2 → 6 |
| 3 | yellow | 18 → 51 | 1 → 4 |
| 3 | green | 2 → 25 | 1 → 6 |

The new data covers all places better, above all the green ones. But where the red cube lies in layouts 2 and
3, still only 9 of 71 and 6 of 41 grasps are of a red cube. Coverage alone does not explain the failures on 28
December: red was not placed in 4 of 6 runs with layout 1 either, where many red cubes had been recorded.

### Start pose of the arm

All 14 policy tests on 28 December started with the arm folded, but with the wrist bent further than a folded
arm in any recording: `wrist_flex` was 76.6° to 79.8°. In the recordings the folded arm never goes above 71.9°
(10,832 frames).

![Dots for the wrist angles of the folded arm in the recordings, crosses for the start of the 14 policy tests. All crosses lie outside the recorded area.](assets/dataset/start-pose.png)

- No recorded frame is within 5° of any of these start poses in all joints. The closest is 5.3° away, in the
  data of these policies (25 December) 11.5°.
- On 25 December the arm was folded in only 15 frames. Now 149 of 288 episodes start folded.
- The turn of the wrist (`wrist_roll`, 6° to 14°), which [Results](results.md) names as different, lies inside
  the recorded range (-6° to 43°). Only the bend is outside.
- This may have contributed to the failures, but it is not proven: one of the runs still built two towers.

The usual rest pose in the recordings (medians): `shoulder_pan` -12°, `shoulder_lift` -104°, `elbow_flex` 98°,
`wrist_flex` 57° (middle half 51° to 63°), `wrist_roll` 14°, `gripper` 9 %.

LeRobot starts a policy in the pose in which the arm happens to be. Since 30 December
`scripts/evaluation/start_pose.py` moves the arm to this rest pose before each test
([Evaluation](evaluation.md#start-pose)). It was tested with a stand-in for the robot, not yet on the arm
itself. Results from before and after this change are not directly comparable.

## Light and cameras

![Three pictures of the table in even lamp light, with a side lamp and in daylight. Below, one marker per session for brightness, uneven brightness and uneven colour. Most sessions have even lamp light.](assets/dataset/light.png)

| Light | Sessions | Minutes | of these shuffled | Uneven brightness | Uneven colour | Colour of the cubes recognised |
| --- | --- | --- | --- | --- | --- | --- |
| Even lamp light | 30 | 136.6 | 36.6 | 4 % to 44 % | 0 % to 4 % | 98 % (n = 683) |
| Daylight from one side | 7 | 34.5 | 28.6 | 10 % to 29 % | 9 % to 34 % | 99 % (n = 182) |
| Side lamp, hard shadows | 4 | 15.3 | 15.3 | 24 % to 63 % | 2 % to 18 % | 99 % (n = 72) |

*Uneven brightness* and *uneven colour* are the difference between the brightest and the darkest (the reddest
and the bluest) part of the table, in % of the middle value. *Recognised*: the raw colour of the cube is
closest to the average of its own colour on 25 December.

- **The camera did not move.** The X, the front rim of the table and the base of the robot stay within 1.6
  pixels in all sessions.
- **No session is too dark, too bright or out of focus.** The table has a brightness of 146 to 166 of 255, and
  the overexposed share is 0.0 %. Dimmed lamps hardly show in this number. Probably the camera adapts its
  exposure. The sharpness (variance of the Laplace filter) stays between 0.7 and 1.6 times the usual value,
  and the highest values come from hard shadows.
- **Red, yellow and green stay apart in every light**, 98.5 % of 937 cubes. The weak point is a lamp that is
  reflected by the top of a cube: green then looks grey in the overhead image (30 of 265 cases in even lamp
  light).
- **The arm often hides the cube from the overhead camera.** In the last second before the jaws close it is
  visible in 80 % of the images (median), and in 15 % of the grasps not at all. The wrist camera sees it in
  99.5 % of the cases 1 s before and in 99.9 % 0.5 s before.
- **Missing:** a dark room, warm light in the evening, direct sun on the table, and shadows of people who move
  around.

## Special situations

| Situation | Grasps | Sessions | First try | Angle |
| --- | --- | --- | --- | --- |
| Less than 3 cm from the rim | 145 | 34 | 88 % | 8.3° |
| Left of the X | 214 | 30 | 95 % | 5.5° |
| Less than 5 cm from the X | 67 | 23 | 100 % | 4.0° |
| Between the X and the robot | 31 | 14 | 97 % | 4.4° |
| Close to another cube (3.4 to 5 cm between the centres) | 150 | 33 | 96 % | 4.8° |
| Touching another cube | 23 | 16 | 96 % | 5.4° |
| On top of another cube | 45 | 22 | 91 % | 7.0° |
| Taken off a wrong tower | 6 | 3 | 100 % | 3.5° |
| After a failed closing | 92 | 24 | - | 6.4° |

What follows after a push differs between the groups:

| Group | Complete pushes | Goes straight on to the next cube | Folds back to the rest pose first | The piece ends before |
| --- | --- | --- | --- | --- |
| 25 Dec | 90 | 80 | 0 | 10 |
| Later, as they fell | 120 | 97 | 18 | 5 |
| Later, shuffled | 159 | 6 | 133 | 20 |

When cubes are shuffled by hand, the arm folds back and waits, and the hand is cut out afterwards. So a policy
sees both: going straight on and folding back first.

How the 288 episodes begin: 188 with an empty X, 40 with one cube on it, 27 with two, 6 with three, and 20
with a cube in the gripper. The rest are short pieces without a grasp or a push.

## Known weaknesses

Sorted by probability times effect. **Probability and effect are estimates**, the evidence is measured. Each
weakness has one recommendation: *record before the training*, *fix the setup*, *solve with DAgger*, *observe*
or *ignore*. With DAgger ([Ross et al. 2011](https://proceedings.mlr.press/v15/ross11a.html)) a policy drives
the arm, a person takes over when it fails, and the correction becomes new training data. LeRobot has it built
in (`--strategy.type=dagger`, after [RaC](https://arxiv.org/abs/2509.07953)).

| Weakness | Evidence | Probability | Effect | Recommendation |
| --- | --- | --- | --- | --- |
| The gripper closes beside the cube again and again | 9 of 14 runs on 28 December. The data has 92 corrections of failed grasps, but only 7 with several failures in a row. A policy sees only the current image and does not know that it just failed | high | high | **solve with DAgger** |
| The arm starts in a pose that is not in the data | All 14 runs: `wrist_flex` 76.6° or more, in the recordings at most 71.9° with a folded arm | high | medium | **fix the setup**: done, the arm now moves to the [usual rest pose](#start-pose-of-the-arm) first |
| The policy picks a cube by its place instead of its colour | The place alone gives the colour in 54 % of the cases (chance 33 %) | medium | high | **observe**: test with red where yellow usually lies |
| Wrong cube on the X or wrong order | One run on 28 December, not repaired. The data has 29 repairs of wrong or crooked towers in 6 sessions | medium | high | **solve with DAgger** |
| The tower leans or falls partly | 26 partly fallen towers and 9 crooked ones in the data | medium | medium | **solve with DAgger** |
| Other light than in the recordings | 73 % of the minutes have even lamp light. No dark room, warm light or direct sun | medium | medium | **fix the setup**: same lamp, shutter closed |
| The overhead camera was moved | It never moved by more than 1.6 pixels, so a policy has never seen it | low | high | **fix the setup**: the X belongs at pixel (316, 253), check it before each test |
| Cubes close to the rim | 28 % of the green cubes land less than 3 cm from the rim. Grasps there: 88 % at the first try (n = 142) | high | low | **observe** |
| The policy never stops | The task is a loop, no recording shows an end | high | low | **ignore**: stop it by hand |
| Two ways after the push | 183 times the arm goes straight on to the next cube, 151 times it folds back first | medium | low | **observe** |
| Start in the middle of a round | With the arm in the rest pose, 11 episodes begin with one cube on the X, 0 with two | low | medium | **fix the setup**: start with an empty X |
| A cube out of reach | Not in the data. After a push at most 0.3 % of the cubes land where nothing was grasped | low | medium | **fix the setup**: put it back by hand |
| Hands or other objects in the image | Cut out of the data, so a policy has never seen them on the table | low | medium | **fix the setup**: keep the table free |
| A cube is lost on the way | 6 of 1,226 transports, so there is little to learn from | low | medium | **observe** |
| Cubes touch or lie on each other | Two cubes touch after 8 % of the pushes (n = 276). Grasps: 23 touching, 45 on top of another cube | low | low | **observe** |

**Nothing has to be recorded before the training.** The situations that are still thin depend on the mistakes
of the new policy. DAgger records exactly these.

### What the new data changes for the failures on 28 December

| Failure of the policies ([Results](results.md)) | Data of these policies (25 Dec) | All sessions | Better? |
| --- | --- | --- | --- |
| Red not placed in 9 of 14 runs, although the gripper closed 6 to 21 times | 32 corrections after a failed grasp, 28 % oblique grasps | 92 corrections, 11 % oblique | yes, but only 7 show several failures in a row |
| Yellow put on the X before red (one run) | no repair of a wrong cube on the X, colour can be guessed from the place | 10 repairs of this kind, 43 % of the minutes shuffled | yes, but the place still gives a hint |
| Tower falls partly | 6 rebuilt towers | 26 | yes |
| Cubes close to the rim (layout 3) | 35 grasps near the three places | 117 | yes |
| Start pose outside the data | closest frame 11.5° away | 5.3° away | closer, but not covered |
| ACT never placed a cube | - | - | cannot be told from the data |

"Better" is about the data. Whether it changes the behaviour of a policy has to be tested.

## Method, limits, not measurable

**How it was measured.** `scripts/dataset/analyze_dataset.py` reads the joint data and every video frame, and
writes `results/dataset/sessions.csv`, `results/dataset/metrics.json` and the figures. It uses
`check_quality.py` for the kinematics, the grasps, SPARC, LDLJ, MI, light and hands. It never writes to the
recordings:

```bash
uv run --with matplotlib python scripts/dataset/analyze_dataset.py
```

The first run takes about 12 minutes, later ones about 2. It does not change the text and the tables of this
page: update them by hand after new recordings. After the standstill cut a new run shows other numbers than
this page.

**How it was checked.**

- With only the four damaged images cut out, the analysis rates all 41 sessions `use` (run in a separate copy).
- Phases: 40 random moments were judged by eye without knowing the result. 32 matched exactly, 37 (92 %) with
  the neighbouring phase.
- Images: contact sheets of all 41 sessions, all 29 repairs and 48 fits of the cube outline were looked at.
- Second way: frames and episodes by the merge of LeRobot (same), towers by `label_eval.py` (414 finished
  towers, here 425; at most one is missing per session), `prepare_dataset.py` run on one session (3,324
  frames, as computed), grasps by `check_quality.py` (1,266 carried cubes, here 1,276).

**Limits.**

- The place of a cube is accurate to a few millimetres, the angle to a few degrees. Where the arm hides the
  cube, only the gripper tells the place.
- Differences between the groups can have several causes: day, light, practice and layout changed together.
- The limits for the verdicts are rules of thumb. No training has tested them.
- `label_eval.py`, which counts the towers in policy tests, missed towers in daylight with a weak lamp until
  30 December: 1 of 36 found in s029 to s031, now all 36. It was only checked in the light of these
  recordings.

**Not measurable** with this data:

- **Force and contact.** The motor load was not recorded. The only hint is how much further the leader closes
  than the follower can (8 % of the opening).
- **Who recorded which session.** The session log names the same operator everywhere.
- **Slipping in the gripper**, unless the cube is lost.
- **The light in lux and the colour temperature.** Only the brightness and colour of the image are known.
- **The success of a policy**, and whether the sessions of 25 December help it.
- **The cause of the failures on 28 December.** Gripper, motors and calibration were not checked at that time.
