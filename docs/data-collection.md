---
icon: lucide/database
---

# Data collection

How demonstrations for imitation learning are recorded on the SO-101 in this project, and why.

## Format

Datasets are stored as **LeRobotDataset v3.0**, the format `lerobot-record` writes:

| Part | Format | Content |
|---|---|---|
| `data/chunk-*/file-*.parquet` | Apache Parquet | one row per frame: `observation.state` (follower joints), `action` (leader joints), timestamps, episode and task index |
| `videos/<camera>/chunk-*/file-*.mp4` | MP4, AV1 | one video stream per camera, many episodes per file |
| `meta/info.json`, `stats.json`, `tasks.parquet`, `episodes/` | JSON, Parquet | schema, normalisation statistics, task texts, episode boundaries |

It is the de facto standard for low-cost arms and is read directly by the policies in LeRobot
(ACT, Diffusion Policy, SmolVLA, pi0) and by the Hugging Face Hub viewer. Other formats in use:

- **RLDS / TFDS**: Open X-Embodiment, Octo, OpenVLA.
- **HDF5**: robomimic, the original ACT / ALOHA code.
- **MCAP / rosbag2**: raw ROS 2 logging; useful as an archive once the ROS 2 stack records too.

Parquet and MP4 are open formats, so converting to any of these is a short script.

## Timestamps

`lerobot-record` stores `timestamp = frame_index / fps`, an ideal grid; when servo positions and
camera frames really arrived is lost. `collect.py record` therefore uses its own recorder
(`scripts/recording/record_session.py`): same teleoperation loop, same LeRobotDataset, plus the raw timing.

| Where | What |
|---|---|
| `raw.timestamps` (column, float64) | per frame: tick start, follower/leader read start and end, send start and end; per camera the V4L2 kernel timestamp, dequeue time, decode-ready time and frame number |
| `raw.action_sent` (column) | goal written to the servos after the `max_relative_target` clamp (`action` is the leader) |
| `raw/episode_NNNNNN_camera_frames.parquet` | every frame each camera delivered, also unused ones, with the frame that used it |
| `raw/episodes.jsonl` | episode anchor on CLOCK_MONOTONIC plus the wall clock at the same moment, loop statistics |

All times are seconds on CLOCK_MONOTONIC relative to the episode anchor (microsecond resolution
even as float32). Columns starting with `raw.` are ignored by LeRobot policies. The `raw/` folder
stays in the session datasets; a merged dataset keeps the `raw.*` columns only.

## Layout

```text
config/robot.yaml                  hardware: ports, ids, servo gains, cameras
config/tasks/<task>.yaml           task text, episode timing, scene variations
data/<task>/sessions/<DDMMYYYY>/<task>_sNNN/  one LeRobotDataset per recording session
data/<task>/sessions.jsonl         session log: operator, time, settings, scene plan, notes
data/<task>/cleaned/<task>_sNNN/    copies without hands, used by merge (clean_session.py)
data/<task>/merged/<task>_<date>/  merged good sessions: the dataset to train on
```

One dataset per session keeps a bad session (camera bumped, wrong lighting, tired operator)
cheap to drop: leave it out of the merge instead of editing a large dataset.

Sessions are grouped by recording day; the numbers continue across days, so every name is unique.
`status` and `merge` read all days. Sessions moved to a subfolder of the day (e.g.
`25122026/Bad/`) are ignored, their numbers are not reused.

## Workflow

```bash
uv run python scripts/recording/collect.py new pick_cube        # task file from the template
uv run python scripts/recording/collect.py record pick_cube     # next session, prints the scene plan
uv run python scripts/recording/collect.py status               # progress per task and session
uv run lerobot-dataset-viz --repo-id local/pick_cube_s001 \
    --root data/pick_cube/sessions/27122026/pick_cube_s001 --episode-index 0   # inspect
uv run python scripts/dataset/check_quality.py stack_cubes -s s018   # rate a session as training data
uv run python scripts/dataset/clean_session.py stack_cubes            # cut hands out (cleaned copies)
uv run python scripts/recording/collect.py merge pick_cube --exclude s002   # training dataset
```

Two recording modes, chosen in the task file:

- **Continuous** (`segment_s` set, e.g. `stack_cubes`): for cyclic tasks whose state the cameras
  show unambiguously. No episode boundaries for the operator; the stream is saved automatically
  every `segment_s` seconds as one dataset episode (training samples action chunks of 1.7 s for SmolVLA
  or 3.3 s for ACT from anywhere, so boundaries only cost the chunks that would cross them). Saving
  runs in a separate process (`scripts/recording/dataset_process.py`) and does not pause teleoperation
  (up to s016 it did, for 1.0 to 1.7 s); at the boundary the next segment starts with the next tick.
  Keys: **Esc / q** stop and save the running segment, **← / r** discard it.
- **Episodes** (`episode_time_s`): **→ / n** episode done, the next starts right away,
  **← / r** redo it, **Esc / q** stop (the running episode is dropped). `reset_time_s` adds an
  unrecorded pause between episodes; episodes under `recording.min_episode_s` are discarded.

## Live dashboard

While `collect.py record` runs, the recorder serves a dashboard (port in `config/robot.yaml`,
e.g. <http://192.168.64.4:8001> from the Mac). It shows the phase and countdown, the scene to set
up, both cameras, leader / follower / sent goal per joint with servo load, and health checks:
loop rate and work time, camera fps, frame age, repeated or skipped camera frames, driver latency,
supply voltage, servo load, temperature and error bits, tracking error, disk space. Issues are
listed live and kept in an event log; saved episodes are listed with their statistics.

Camera and control loop both run at 30 Hz without being synchronised. Depending on their phase,
a tick can take the same camera frame twice and skip the next one; the dashboard shows this as
"repeat" and "skips", and `raw.timestamps` records it per frame.

## Quality check

`scripts/dataset/check_quality.py stack_cubes` rates every session after recording (not during it: the CPU
load disturbs the servo bus) and only reads the datasets. Standstill of 0.5 s and more is cut
first, so later trimming does not change the result.

| Column | Meaning | Flagged |
|---|---|---|
| `time` | duration of a cube transport vs. s005-s017, corrected for distance and level | > 1.2 |
| `sparc`, `ldlj`, `sub` | smoothness: spectral arc length, dimensionless jerk, speed peaks per transport | SPARC < -2.15 |
| `miss` | cubes released away from the stack (one that falls off afterwards is not noticed) | > 10 % (at least 2) |
| `mi` | mutual information of state and next actions: same situation, same action? | < 0.8 |
| `table`, `r/b` | brightness and colour of the light, for information | table < 90 or > 235, > 3 % white |

`GOOD` = nothing flagged, `CHECK` = one reason, `POOR` = several. The limits separate s001-s004 from
the later sessions; they say nothing about the success rate of a trained policy. With `-s`, every
dropped or misplaced cube is listed with its time.

## Cutting hands out

Shuffling the cubes by hand between two towers breaks the link between colour and position, but
the hand is in the images. `scripts/dataset/clean_session.py stack_cubes` cuts every stretch with a hand on
the table (plus 0.5 s on both sides) out of all sessions that show one and writes a copy to
`data/<task>/cleaned/`; the original stays untouched. The episode is split at each cut, because
the cubes jump there. `--still 1.5` cuts long standstill in the same step ([why
1.5 s](dataset.md#build-the-training-dataset)), `--dry-run` only lists the cuts. Each copy is checked afterwards: joint data identical, no hands on the table. Single frames that
arrived damaged from a camera are left out as well, but only in sessions that need a copy for another
reason or are cleaned with `--still`.

The detection does not see fingers over the robot base (top centre of the overhead image). Look at
these places yourself after shuffling and cut them with `--cut`, as in s051.

`collect.py merge` takes the cleaned copy where there is one and stops if a session shows hands
or was not checked by `check_quality.py`. While recording, keep the arm still for a second before
and after reaching in: then nothing of the task is lost.

The hand on the leader arm sometimes shows in the top right corner of the overhead image. It is only
cut there within 2 s of a hand on the table, that is while reaching in or out. Otherwise it stays: it
moves no cubes, and in a test with s019-s028 the corner did not help to predict the next motion.

## What makes a good demonstration

**Consistency beats volume.** The policy imitates whatever is in the data, hesitations included.

- One strategy per task: same grasp, same approach direction, same order of sub-steps.
- Start and end every episode in the same pose (rest pose).
- Move smoothly and decisively; no corrections mid-air, no pauses to think.
- Keep only successful episodes: re-record (← / r) every failure right away.
- End the episode (→ / n) once the task is done instead of waiting for the timer.

**Plan the variation.** Generalisation comes from systematic coverage, not from luck.

- Object positions: a taped grid on the table, cycled through by the scene plan in the task file.
- Add orientation, distractor objects and lighting changes only once the base task works.
- Hold out a few positions for evaluation that never appear in the training data.

**Keep the setup fixed.**

- Mount the scene camera rigidly; moving it between sessions shifts the whole image distribution.
- Same camera resolution, fps and servo gains for all sessions of a task (logged per session).
- Keep the follower tuned before recording: lag and sag end up in the data as the policy target.

**How much data.** For a single task with ACT or a SmolVLA fine-tune, about 50 episodes is a
common starting point (for example 10 per position over 5 positions); more positions and
conditions need proportionally more. Train early on the first sessions to find gaps in coverage.
