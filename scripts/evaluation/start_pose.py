"""Start pose of a run: the arm moves to the rest pose of the recordings before the policy takes over.

LeRobot starts a policy in the pose in which the arm happens to lie. On 28 Dec 2026 the wrist was bent further (77 to
80 degrees) than with a folded arm in any recording (at most 72), so the policies started outside their training data.
The movement is a straight line of all joints. That is only safe if the arm is already folded, so this is checked first.
"""

import time

# Median of the folded arm in the recordings, in degrees, gripper in % (docs/dataset.md, "Start pose of the arm")
REST = {
    "shoulder_pan": -12.0,
    "shoulder_lift": -104.0,
    "elbow_flex": 98.0,
    "wrist_flex": 57.0,
    "wrist_roll": 14.0,
    "gripper": 9.0,
}
# How far each joint may be away before the movement. Lift and elbow decide whether the arm is folded.
FOLDED = {
    "shoulder_pan": 45,
    "shoulder_lift": 15,
    "elbow_flex": 15,
    "wrist_flex": 45,
    "wrist_roll": 45,
}
ARRIVED = dict.fromkeys(FOLDED, 10)  # and after it: more means that something blocks the arm
SECONDS, HZ = 3.0, 50


def too_far(position, limits):
    """Joints that are further away from the rest pose than allowed, as text. A missing value counts as too far."""
    return [
        f"{joint} is at {position[joint]:.0f} instead of {REST[joint]:.0f} degrees"
        for joint, limit in limits.items()
        if not abs(position[joint] - REST[joint]) <= limit
    ]


def move_to_rest(robot, stop):
    """Move to the rest pose in 3 s. Returns False if Ctrl+C came in between, ends the program if it is not safe."""

    def read():
        seen = robot.get_observation()
        return {joint: float(seen[f"{joint}.pos"]) for joint in REST}

    begin = read()
    if wrong := too_far(begin, FOLDED):
        raise SystemExit(
            f"The arm is not folded: {', '.join(wrong)}. Fold it like at the start of a recording, then start again."
        )
    print("Moving to the rest pose of the recordings (3 s)", flush=True)
    steps = round(SECONDS * HZ)
    for k in range(1, steps + 1):
        if stop.is_set():
            return False
        part = k / steps
        robot.send_action({f"{j}.pos": begin[j] * (1 - part) + REST[j] * part for j in REST})
        time.sleep(1 / HZ)
    if stop.wait(0.5):  # let it settle
        return False
    if wrong := too_far(read(), ARRIVED):
        raise SystemExit(
            f"The arm did not reach the rest pose: {', '.join(wrong)}. Check what blocks it."
        )
    return True


def install():
    """Call before the rollout starts. The pose to which the arm returns at the end stays the one it was found in."""
    from lerobot.rollout.strategies.sentry import SentryStrategy

    run = SentryStrategy.run

    def run_from_rest(strategy, ctx):
        if move_to_rest(ctx.hardware.robot_wrapper, ctx.runtime.shutdown_event):
            run(strategy, ctx)

    SentryStrategy.run = run_from_rest
