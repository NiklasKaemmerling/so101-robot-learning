---
icon: lucide/flask-conical
---

# Evaluation

Install the dependencies with `uv sync --group policy`. Labeling needs `ffmpeg`. Trained policies
belong in `outputs/train/`.

## Test a policy on the robot

`scripts/evaluation/run_eval.sh` runs a policy without a break, records it, and labels every subtask from the overhead camera.
Run it directly on macOS, not in a Linux VM: only macOS can use the Mac's GPU.

1. Copy the follower's calibration file from the machine that made the recordings to
    `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<ROBOT_ID>.json`. Do not calibrate again: the policies
    learned with this calibration. If LeRobot asks to calibrate, stop and check the file and its name.
2. Copy `.env.example` to `.env` in the repo root and fill it in (`run_eval.sh` loads it):

        ROBOT_PORT=/dev/tty.usbmodem...   # lerobot-find-port
        ROBOT_ID=...                      # name of the calibration file without .json
        CAM_OVERHEAD=0                    # lerobot-find-cameras opencv
        CAM_WRIST=1
        P_GAIN=...                        # the values used for the recordings
        D_GAIN=...
        MAX_STEP=30                       # max_relative_target, 30 in all recordings

3. Check a new policy in shadow mode first. You drive the arm with the leader, the policy only computes. Its commands
    never reach the arm. Add `LEADER_PORT` and `LEADER_ID` (calibration file of the leader, in
    `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/`) to `.env`, then:

        SHADOW=1 scripts/evaluation/run_eval.sh outputs/train/act_stack_cubes_noidle/checkpoints/100000/pretrained_model 120

    Hold the leader in the same pose as the follower before you start: the follower moves to it within 3 seconds. Do the
    normal task for at least one loop. Before the time is over, bring the arm to a safe resting pose, because the motors
    switch off at the end. http://localhost:8765 shows live where the policy wants each joint. At the end you get a
    report on jumps, positions outside the recordings and goals far from the arm (also in `eval/shadow.json`).
    A clean report is no proof that the policy is safe, because it did not drive the arm itself.
4. Put the cubes on the table, fold the arm, keep a hand near the power switch, and start with 60 seconds:

        scripts/evaluation/run_eval.sh outputs/train/act_stack_cubes_noidle/checkpoints/100000/pretrained_model 60

    The arm first moves to its [start pose](#start-pose), then the policy takes over.
    Ctrl+C stops early and still saves and labels the recording.
    Watch it live at http://localhost:8765: both cameras, the current subtask, results so far and loop speed. The page
    can only watch, not control. By default only this computer can open it. To watch from elsewhere, use one of these:

    - Tailscale on both computers: `tailscale serve 8765` on the robot computer, then open the address it prints.
      Everyone in your Tailscale network who may reach this computer can watch.
    - SSH: `ssh -L 8765:localhost:8765 <user>@<robot computer>`, then open http://localhost:8765 on your computer.

    Someone must stay next to the robot with the power switch while a policy runs.
    To let the policy look at the cameras more often, set `REPLAN` to the seconds between two looks:

        REPLAN=0.4 scripts/evaluation/run_eval.sh <checkpoint>/pretrained_model 60

    The policy then runs as a second process on the same computer (LeRobot's policy server) while the arm keeps moving.
    SmolVLA uses RTC. ACT cannot do RTC: steps that are already over are skipped and 5 steps are blended. Without
    `REPLAN`, ACT looks every 3.3 s and SmolVLA every 1.7 s, and the arm waits for each plan. Compare both on the robot:
    planning more often reacts faster, but it can also make the arm hesitate.
5. Look at `eval/labels.mp4` in the new `data/rollout_...` folder. It shows the labels in the video.

The overhead camera must stand as it did for the recordings. A cube counts as placed only if the image shows it: right
color, at the marked spot, at the right height, fully visible, no gripper beside it, for 0.3 s. If the camera moved,
measure the X in a 320x240 image and pass its place: `python scripts/evaluation/label_eval.py <recording> --mark <x> <y - 8>`.
Compare several recordings in one table: `python scripts/evaluation/label_eval.py data/rollout_*`.

Until 30 December the labeling missed most towers in daylight, because the yellowish table looked like the yellow cube.
Label older recordings made in daylight again with the same command. It overwrites their `eval/` folder.

## Start pose

Before each run the arm moves within 3 seconds to the rest pose of the recordings
([why](dataset.md#start-pose-of-the-arm)). All joints move at once in a straight line, so the arm must be folded already:

- If the arm is not folded, it does not move, and the program ends with "The arm is not folded" and the joints that are
  too far away. Fold it like at the start of a recording and start again.
- If something blocks the arm, the program ends with "The arm did not reach the rest pose". The policy does not start.
- Ctrl+C also stops this movement.
- After the run the arm goes back to the pose in which it was found, as before.
- In shadow mode the arm does not move there, because the leader drives it.

This was tested with a stand-in for the robot, not yet on the arm. For the first run on the arm:

1. Take the cubes off the table and fold the arm. Keep a hand on the power switch.
2. Start a run of 10 seconds: `scripts/evaluation/run_eval.sh <checkpoint>/pretrained_model 10`.
3. After "Moving to the rest pose of the recordings (3 s)" the arm should move slowly and only a little, mostly in the
   wrist, without touching the table. If it does anything else, switch off the power. After the 3 seconds the policy moves
   the arm.

Do not compare results from before and after 30 December directly: the runs started in another pose.

## Compare policies

`scripts/evaluation/test_policies.py` guides you through a fair comparison. You can stop at any time, the next start continues.

     source .venv/bin/activate
     python scripts/evaluation/test_policies.py act     # first choice: 4 ACT policies, 3 cube layouts, 60 s each
     python scripts/evaluation/test_policies.py final   # best ACT and 3 SmolVLA policies, 5 cube layouts, 120 s each
     python scripts/evaluation/test_policies.py table   # results so far

Each day starts with one reference run of the SmolVLA expert policy. If it builds no tower, check the robot first. The
overhead camera checks before each run that the cubes lie at the same places for every policy. Test a policy that never
drove the arm in shadow mode first (see above).

Do not touch the cubes during a run. The labeler sees hands: that subtask gets the outcome `hand` and does not count,
and a tower counts only if no hand helped since its loop began. These runs never use `REPLAN`: it worked badly on our robot.
