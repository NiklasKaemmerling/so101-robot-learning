"""Shadow mode: a person drives the arm with the leader, the policy computes its commands, but they never reach the motors.

Every command to the arm goes through SOFollower.send_action. In shadow mode only the leader thread gets past it.
Policy goals, holds and the return to the start position are caught there. The policy's goals are compared with what
is normal in our recordings, and the result is printed and saved in <recording>/eval/shadow.json.
"""

import json
import threading
import time
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
KEYS = [f"{j}.pos" for j in JOINTS]
# A goal that changes more than this from one step to the next is a jump: twice the 99.9th percentile of the recordings
JUMP = np.array([9.0, 9.4, 9.4, 6.6, 5.0, 16.5])
MARGIN = 5.0  # allowed distance outside the joint range of the recordings
RAMP = 3.0  # seconds in which the arm moves from where it is to where the leader is
HZ = 30


class Shadow:
    def __init__(self, policy, max_step):
        from safetensors.numpy import load_file

        stats = load_file(next(Path(policy).glob("policy_postprocessor*unnormalizer*.safetensors")))
        self.low, self.high, self.max_step = stats["action.min"], stats["action.max"], max_step
        self.human = self.thread = self.previous = None
        self.stop = threading.Event()
        self.steps, self.blocked, self.apart = 0, 0, []
        self.count = {"jump": 0, "outside range": 0, "far from arm": 0, "not a number": 0}
        self.worst = {"jump": 0.0, "outside range": 0.0, "far from arm": 0.0}
        self.events, self.wild, self.failed = [], 0, False

    def install(self):
        """Call before the rollout starts, so that nothing can reach the motors unchecked."""
        from lerobot.robots.so_follower.so_follower import SOFollower
        from lerobot.rollout.configs import SentryStrategyConfig
        from lerobot.rollout.strategies.sentry import SentryStrategy

        shadow, real, setup, teardown = (
            self,
            SOFollower.send_action,
            SentryStrategy.setup,
            SentryStrategy.teardown,
        )

        def send_action(robot, action):
            if shadow.thread is not None and threading.current_thread() is shadow.thread:
                return real(robot, action)
            shadow.blocked += 1
            return dict(action)

        def start(strategy, ctx):
            if ctx.hardware.teleop is None:
                raise RuntimeError("Shadow mode needs the leader arm (--teleop.type=so101_leader)")
            dataset, add_frame = ctx.data.dataset, ctx.data.dataset.add_frame

            def add(frame):  # record what the arm was really told, and the policy's goal beside it
                human = shadow.human
                add_frame(
                    {
                        **frame,
                        "policy.action": frame["action"],
                        "action": np.array([human[k] for k in KEYS], np.float32),
                    }
                )

            dataset.add_frame, shadow.root = add, Path(dataset.root)
            shadow.thread = threading.Thread(
                target=shadow.drive, args=(ctx,), name="leader", daemon=True
            )
            shadow.thread.start()
            while shadow.human is None and not ctx.runtime.shutdown_event.is_set():
                time.sleep(0.01)
            setup(strategy, ctx)

        def end(strategy, ctx):
            shadow.stop.set()
            if shadow.thread is not None:
                shadow.thread.join(2)
            shadow.failed = bool(ctx.policy.inference.failed)
            teardown(strategy, ctx)
            shadow.report()

        SOFollower.send_action, SentryStrategy.setup, SentryStrategy.teardown = (
            send_action,
            start,
            end,
        )
        SentryStrategyConfig.extra_dataset_features = lambda config: {
            "policy.action": {"dtype": "float32", "shape": (6,), "names": KEYS}
        }

    def drive(self, ctx):
        """The leader thread: the only one that may move the arm."""
        wrapper, leader, first = (
            ctx.hardware.robot_wrapper,
            ctx.hardware.teleop,
            ctx.hardware.initial_position,
        )
        begin = due = time.monotonic()
        try:
            while not self.stop.is_set():
                goal, a = leader.get_action(), min((time.monotonic() - begin) / RAMP, 1)
                goal = {k: float(first[k] + a * (goal[k] - first[k])) for k in KEYS}
                with wrapper._lock:
                    wrapper.inner.send_action(goal)
                self.human = goal
                due = max(due + 1 / HZ, time.monotonic())
                time.sleep(due - time.monotonic() if due > time.monotonic() else 0)
        except Exception as error:
            print(f"SHADOW MODE STOPPED, the leader thread failed: {error}", flush=True)
            ctx.runtime.shutdown_event.set()

    def check(self, goal, position):
        """Compare one policy goal with what is normal. Returns what the live view shows."""
        goal, position, human = (
            np.array([float(x[k]) for k in KEYS]) for x in (goal, position, self.human)
        )
        self.steps += 1
        found = {}
        if not np.isfinite(goal).all():
            found["not a number"] = (int(np.argmin(np.isfinite(goal))), 0.0)
        else:
            outside = np.maximum(self.low - goal, goal - self.high)
            tests = {
                "outside range": (outside, MARGIN),
                "far from arm": (np.abs(goal - position), self.max_step),
            }
            if self.previous is not None:
                tests["jump"] = (np.abs(goal - self.previous), JUMP)
            for name, (value, limit) in tests.items():
                k = int(np.argmax(value - limit))
                self.worst[name] = max(self.worst[name], float(value.max()))
                if (value > limit).any():
                    found[name] = (k, float(value[k]))
                if name == "jump" and (value > 2 * limit).any():
                    self.wild += 1  # larger than any human one
            self.previous = goal
            self.apart.append(np.abs(goal - human))
        for name, (k, value) in found.items():
            self.count[name] += 1
            self.events.append(
                {"step": self.steps, "what": name, "joint": JOINTS[k], "by": round(value, 1)}
            )
        clean = lambda v: [round(float(x), 1) if np.isfinite(x) else None for x in v]
        return {
            "joints": JOINTS,
            "policy": clean(goal),
            "arm": clean(position),
            "human": clean(human),
            "low": clean(self.low),
            "high": clean(self.high),
            "steps": self.steps,
            "count": dict(self.count),
            "events": self.events[-6:],
        }

    def report(self):
        if not self.steps:
            return print("Shadow mode: the policy sent no commands")
        apart = np.median(self.apart, 0) if self.apart else np.full(6, np.nan)
        result = {
            "steps": self.steps,
            "commands kept from the arm": self.blocked,
            "count": self.count,
            "worst": {k: round(v, 1) for k, v in self.worst.items()},
            "median distance to your driving": dict(zip(JOINTS, apart.round(1).tolist())),
            "events": self.events,
        }
        (self.root / "eval").mkdir(exist_ok=True)
        (self.root / "eval/shadow.json").write_text(json.dumps(result, indent=2))
        print(f"\nSHADOW MODE: {self.steps} policy commands checked, none were sent to the arm")
        for name, n in self.count.items():
            print(
                f"  {name:14s} {n:5d} times ({100 * n / self.steps:.1f}%)"
                + (f", largest {self.worst[name]:.1f}" if name in self.worst else "")
            )
        print(
            "  median distance to your driving: "
            + ", ".join(f"{j} {v:.1f}" for j, v in zip(JOINTS, apart))
        )
        if self.failed:
            verdict = "DO NOT run this policy on the arm yet: the policy stopped with an error, for example an invalid number (see above)."
        elif self.count["not a number"] or self.count["outside range"]:
            verdict = "DO NOT run this policy on the arm yet: it wants positions that are not in the recordings."
        elif self.wild:
            verdict = f"DO NOT run this policy on the arm yet: {self.wild} wild jumps, larger than people make."
        elif self.steps < 30 * HZ:
            verdict = "Too short to judge. Drive at least one full loop."
        elif self.count["jump"] > 0.005 * self.steps:
            verdict = "Look at the jumps before you run this policy on the arm."
        else:
            verdict = "Nothing unusual found. This is no proof: the policy did not drive. Start the real run short, with a hand on the power switch."
        print("  -> " + verdict)
