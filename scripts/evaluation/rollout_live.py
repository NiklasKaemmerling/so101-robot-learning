"""lerobot-rollout with a live view: same options, plus a dashboard at http://localhost:8765 while the policy runs.

The robot loop only hands over a copy of the newest camera images, at most 10 times per second, and never waits.
Tracking, labeling and the web server run in their own process (scripts/evaluation/live_view.py). The page can only watch.
Before the policy starts, the arm moves to the rest pose of the recordings (scripts/evaluation/start_pose.py).
Settings: LIVE_PORT (default 8765), LIVE_HOST (default 127.0.0.1, so only this computer can open it).
"""

import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    import live_view
    from lerobot.rollout.strategies.sentry import SentryStrategy
    from lerobot.scripts.lerobot_rollout import main as rollout

    policy = os.environ.get("POLICY") or next(
        (a.split("=", 1)[1] for a in sys.argv if a.startswith("--policy.path=")), "?"
    )
    frames = mp.get_context("spawn").Queue(maxsize=2)
    viewer = mp.get_context("spawn").Process(
        target=live_view.serve,
        daemon=True,
        args=(
            frames,
            policy,
            os.environ.get("LIVE_HOST", "127.0.0.1"),
            int(os.environ.get("LIVE_PORT", "8765")),
        ),
    )
    viewer.start()
    shadow = None
    if os.environ.get("SHADOW"):  # the leader drives, the policy is only checked
        from shadow import Shadow

        shadow = Shadow(policy, float(os.environ["MAX_STEP"]))
        shadow.install()
    else:
        import start_pose

        start_pose.install()
    original = SentryStrategy._log_telemetry
    ticks, last = 0, 0.0

    def hand_over(obs, step, runtime):
        nonlocal ticks, last
        original(obs, step, runtime)
        ticks += 1
        extra = (
            shadow.check(step["action"], obs)
            if shadow and step is not None and obs is not None
            else None
        )
        now = time.monotonic()
        if obs is None or now - last < 0.095:
            return
        last = now
        try:
            frames.put_nowait(
                (now, ticks, obs["overhead"], obs["wrist"], float(obs["gripper.pos"]), extra)
            )
        except queue.Full:
            pass  # the viewer is behind: skip this image

    SentryStrategy._log_telemetry = staticmethod(hand_over)
    try:
        rollout()
    finally:
        frames.cancel_join_thread()
        try:
            frames.put(None, timeout=1)
        except queue.Full:
            pass
        viewer.join(3)


if __name__ == "__main__":
    main()
