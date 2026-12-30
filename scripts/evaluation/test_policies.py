"""Compare policies on the robot under equal conditions. Guides through every run and can be stopped and continued.

Usage (after `source .venv/bin/activate`):
  python scripts/evaluation/test_policies.py act      every ACT policy: 3 cube layouts, 60 s each
  python scripts/evaluation/test_policies.py final    best ACT and three SmolVLA policies: 5 cube layouts, 120 s each
  python scripts/evaluation/test_policies.py table    only show the results so far
Options: --policies <checkpoint>/pretrained_model ...   test these instead     --seconds, --layouts   change the size

Each day starts with one reference run, to see that robot and cameras still work as before. The policies take turns
within a layout, so a change of the light or the motors does not hit only one of them. The first time a layout is used,
you place the cubes and the overhead camera stores the places. Later it tells you where each cube has to go.

Rule for all runs: do not touch the cubes. If something dangerous happens, stop with Ctrl+C. It counts as a failure.
Runs always go without REPLAN. Recordings: data/test_<time>_<policy>, layouts: data/test_layouts.json.
"""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from label_eval import SUBTASKS, H, W, cube_masks, densest, look
from start_pose import REST

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LAYOUTS = DATA / "test_layouts.json"
CUBES = ["red", "yellow", "green"]
MARK = (158, 118)
TOLERANCE = 7  # pixels in a 320x240 image, a cube is about 18 wide
REFERENCE = "outputs/train/smolvla_finetune_stack_cubes_expert/checkpoints/004000/pretrained_model"
ACT = [
    f"outputs/train/act_{n}/pretrained_model"
    for n in (
        "stack_cubes_noidle/checkpoints/100000",
        "stack_cubes_noidle_strict/checkpoints/100000",
        "stack_cubes_noidle_from_s005/checkpoints/100000",
        "finetune_stack_cubes_expert/checkpoints/020000",
    )
]
SMOLVLA = [REFERENCE] + [
    f"outputs/train/smolvla_{n}/checkpoints/020000/pretrained_model"
    for n in ("stack_cubes_noidle_strict", "stack_cubes_noidle_from_s005")
]


def short(policy):
    run, _, step = Path(policy).parts[-4:-1]
    return f"{run.replace('_stack_cubes', '')}_{int(step) // 1000}k"


def setting(name):
    """From the environment or .env, like run_eval.sh."""
    if os.environ.get(name):
        return os.environ[name]
    for line in (ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []:
        k, _, v = line.partition("=")
        if k.strip() == name:
            return v.split("#")[0].strip()
    sys.exit(f"{name} is missing in .env")


def ask(text, options):
    while True:
        a = input(f"{text} ").strip().lower()
        if a in options:
            return a


# ---------- results ----------


def results():
    """All runs that count, oldest first."""
    runs = []
    for f in sorted(DATA.glob("test_*/eval/test.json")):
        r = json.loads(f.read_text())
        summary = f.with_name("summary.json")
        if r["counts"] and summary.exists():
            runs.append({**r, "summary": json.loads(summary.read_text())})
    return runs


def placed(s):
    return sum(s[x]["success"] for x in SUBTASKS[:3])


def score(runs):
    """Towers per planned minute, then placed cubes per minute. A run stopped early gets no bonus for being short."""
    minutes = sum(r["seconds"] for r in runs) / 60
    return sum(r["summary"]["towers"] for r in runs) / minutes, sum(
        placed(r["summary"]) for r in runs
    ) / minutes


def table(stages=("act", "final", "reference")):
    runs = results()
    for stage in stages:
        groups = defaultdict(list)
        for r in runs:
            if r["stage"] == stage:
                groups[r["policy"]].append(r)
        if not groups:
            continue
        print(
            f"\n{stage.upper()}\n{'policy':34s} {'runs':>4s} {'towers/min':>10s} {'cubes/min':>9s}  {'red':>6s} {'yellow':>6s} {'green':>6s}  {'collapse':>8s} {'timeout':>7s} {'stopped':>7s}  towers per run"
        )
        for policy, rs in sorted(groups.items(), key=lambda g: score(g[1]), reverse=True):
            cell = lambda x: (
                f"{sum(r['summary'][x]['success'] for r in rs)}/{sum(r['summary'][x]['total'] for r in rs)}"
            )
            count = lambda what: sum(r["summary"][x][what] for r in rs for x in SUBTASKS)
            towers, cubes = score(rs)
            print(
                f"{short(policy):34s} {len(rs):4d} {towers:10.2f} {cubes:9.2f}  "
                + " ".join(f"{cell(x):>6s}" for x in SUBTASKS[:3])
                + f"  {count('collapse'):8d} {count('timeout'):7d} {sum(r['stopped'] for r in rs):7d}  "
                + " ".join(
                    str(r["summary"]["towers"])
                    for r in sorted(rs, key=lambda r: (r["layout"], r["time"]))
                )
            )
    if not runs:
        print("No results yet")
    else:
        print(
            "\nFew runs only show big differences. If two policies are close, run more layouts with just these two."
        )


# ---------- cube layouts ----------


def find(frame):
    """Places of the cubes in an overhead picture (BGR), None for a cube that is not fully visible."""
    f = cv2.cvtColor(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)[
        None
    ]
    cubes = look(f, MARK)[0][0]
    # A cube that reflects the lamp looks almost grey (green) or white (yellow). Accept weaker colors for them, but only
    # for a single spot of the size of a cube: a tinted table or shadow is larger.
    red, green, blue = (f[..., i].astype(np.int16) for i in range(3))
    weak = {
        1: (red > blue + 18)
        & (green > blue + 4)
        & (red > green + 3)
        & (red < green + 60)
        & (red > 100)
        & ~cube_masks(f)[0],
        2: (green > red + 5) & (green >= blue - 4) & (green < 105),
    }
    for k, m in weak.items():
        if cubes[k][2] > 120:
            continue
        m[:, :40] = m[:, 212:] = m[:, :, :25] = m[:, :, 298:] = False
        x, y, n = densest(m)[0]
        around = m[0, max(int(y) - 20, 0) : int(y) + 20, max(int(x) - 20, 0) : int(x) + 20].sum()
        cubes[k] = x, y, n if n > 0.6 * around else 0, 0
    return {c: [float(x), float(y)] if n > 120 else None for c, (x, y, n, _) in zip(CUBES, cubes)}


def see():
    """Picture of the overhead camera and the places of the cubes in it."""
    camera = cv2.VideoCapture(int(setting("CAM_OVERHEAD")))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    frame, end = None, time.monotonic() + 1.5  # the exposure needs a moment
    while time.monotonic() < end:
        ok, image = camera.read()
        if ok:
            frame = image
    camera.release()
    if frame is None:
        sys.exit(
            "No picture from the overhead camera. Check CAM_OVERHEAD and the camera permission of the terminal."
        )
    return frame, find(frame)


def show(frame, goal, now):
    """Open a picture: a circle where each cube has to go, a small cross where the camera sees it."""
    frame = frame.copy()
    for c, color in zip(CUBES, ((60, 60, 255), (0, 200, 255), (60, 200, 60))):
        if goal:
            x, y = (round(2 * v) for v in goal[c])
            cv2.circle(frame, (x, y), 24, color, 2)
            cv2.putText(
                frame, c, (x + 27, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
            )
        if now[c]:
            cv2.drawMarker(
                frame, tuple(round(2 * v) for v in now[c]), color, cv2.MARKER_CROSS, 14, 2
            )
    path = DATA / "test_place.png"
    cv2.imwrite(str(path), frame)
    if sys.platform == "darwin":
        subprocess.run(["open", "-g", path])
    print(f"  Picture with the target places: {path}")


def direction(dx, dy):
    return " and ".join(
        f"{abs(d):.0f} px {w}"
        for d, w in ((dx, "right" if dx > 0 else "left"), (dy, "down" if dy > 0 else "up"))
        if abs(d) >= 3
    )


def place(number):
    """Wait until the cubes are at the places of this layout. The first time, store them."""
    layouts = json.loads(LAYOUTS.read_text()) if LAYOUTS.exists() else {}
    goal = layouts.get(str(number))
    if goal:
        print(f"Layout {number}: put the cubes back. The camera checks their places.")
    else:
        print(
            f"Layout {number} is new: spread the cubes where they also lay in the recordings, away from the X and from the other layouts."
        )
    while True:
        if ask("[Enter] check, [q] quit", ("", "q")) == "q":
            raise SystemExit
        frame, now = see()
        problems = [
            f"  {c}: not recognized (hidden by the arm, outside the table, or a strong reflection: turn it a little)"
            for c in CUBES
            if not now[c]
        ]
        if not problems and goal:
            for c in CUBES:
                dx, dy = goal[c][0] - now[c][0], goal[c][1] - now[c][1]
                if np.hypot(dx, dy) > TOLERANCE:
                    problems.append(f"  {c}: move it {direction(dx, dy)} (in the camera picture)")
        elif not problems:
            problems = [
                f"  {c}: too close to the X"
                for c in CUBES
                if np.hypot(now[c][0] - MARK[0], now[c][1] - MARK[1]) < 25
            ]
        if problems:
            print("\n".join(problems))
            show(frame, goal, now)
            continue
        if not goal:
            layouts[str(number)] = now
            LAYOUTS.write_text(json.dumps(layouts, indent=2))
        print("  Cubes are in place.")
        return


# ---------- runs ----------


def check(out):
    """Start pose and closed gripper of a run, to notice a robot that is not as before."""
    state = np.stack(
        pd.concat(pd.read_parquet(p) for p in sorted((out / "data").rglob("*.parquet")))[
            "observation.state"
        ]
    )
    grip = state[:, 5]
    held = grip[(grip > 8) & (grip < 22)]
    return [round(float(x), 1) for x in state[0]], round(float(np.median(held)), 1) if len(
        held
    ) > 30 else None


def run(stage, policy, layout, seconds):
    out = DATA / f"test_{datetime.now():%Y%m%d_%H%M%S}_{short(policy)}"
    env = {**os.environ, "OUT": str(out)}
    for name in ("REPLAN", "SHADOW"):
        env.pop(name, None)
    begin = time.monotonic()
    before = signal.signal(
        signal.SIGINT, lambda *_: None
    )  # Ctrl+C stops the robot program, not this one
    try:
        subprocess.run(
            [ROOT / "scripts/evaluation/run_eval.sh", policy, str(seconds)], env=env, cwd=ROOT
        )
    finally:
        signal.signal(signal.SIGINT, before)
    if not (out / "eval/summary.json").exists():
        print(f"\nThis run has no result ({time.monotonic() - begin:.0f} s). It will be repeated.")
        return None
    s = json.loads((out / "eval/summary.json").read_text())
    pose, grip = check(out)
    stopped = (
        s["minutes"] * 60 < 0.8 * seconds
    )  # recordings are about 10% shorter than the run: no steps while the policy computes
    print(
        f"\n{short(policy)}: {s['towers']} towers, {placed(s)} cubes placed. Closed gripper: {grip if grip else '-'} (26 Dec 2026: 14 to 15)."
    )
    far = np.abs(np.array(pose) - list(REST.values()))[:5].max()  # without the gripper
    if far > 10:
        print(f"Note: the arm started {far:.0f} degrees away from the rest pose of the recordings.")
    if s["hands"]:
        print(
            f"A hand was in the picture {s['hands']} times, so this run is not comparable. Better repeat it."
        )
    if stopped:
        print(
            "The run ended early. Count it if the policy was the reason, repeat it if it was something else (cable, camera, program error)."
        )
    counts = ask("Does this run count? [y] yes, [n] no, repeat it", ("y", "n")) == "y"
    r = dict(
        stage=stage,
        policy=policy,
        layout=layout,
        seconds=seconds,
        time=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        counts=counts,
        stopped=stopped,
        pose=pose,
        gripper=grip,
    )
    (out / "eval/test.json").write_text(json.dumps(r, indent=2))
    return {**r, "summary": s} if counts else None


def reference(seconds=120):
    today = f"{datetime.now():%Y-%m-%d}"
    while not any(r["stage"] == "reference" and r["time"].startswith(today) for r in results()):
        print(f"\n=== Reference run of today: {short(REFERENCE)}, {seconds} s ===")
        place(1)
        ready()
        r = run("reference", REFERENCE, 1, seconds)
        if r and r["summary"]["towers"] == 0:
            print(
                "\nNo tower. On 26 Dec 2026 this policy built 1 to 3 in two minutes. Check gripper, wrist, cameras and calibration file first:\n"
                "results from a changed robot cannot be compared."
            )
            if ask("[q] quit and check, [c] continue anyway", ("q", "c")) == "q":
                for f in DATA.glob(
                    "test_*/eval/test.json"
                ):  # so that the next start repeats the reference run
                    d = json.loads(f.read_text())
                    if d["time"] == r["time"]:
                        f.write_text(json.dumps({**d, "counts": False}, indent=2))
                raise SystemExit


def ready():
    if (
        ask(
            "Arm folded, hand near the power switch? It moves to the rest pose first. [Enter] start, [q] quit",
            ("", "q"),
        )
        == "q"
    ):
        raise SystemExit


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("stage", choices=["act", "final", "table"])
    p.add_argument("--policies", nargs="+")
    p.add_argument("--seconds", type=int)
    p.add_argument("--layouts", type=int)
    a = p.parse_args()
    if a.stage == "table":
        return table()
    seconds, layouts = (
        a.seconds or {"act": 60, "final": 120}[a.stage],
        a.layouts or {"act": 3, "final": 5}[a.stage],
    )
    policies = a.policies
    if not policies and a.stage == "act":
        policies = ACT
    if not policies:
        tested = defaultdict(list)
        for r in results():
            if r["stage"] == "act":
                tested[r["policy"]].append(r)
        if not tested:
            sys.exit(
                "First run: python scripts/evaluation/test_policies.py act   (or name the policies with --policies)"
            )
        best = max(tested, key=lambda x: score(tested[x]))
        good = score(tested[best])[1] > 0
        print(
            f"Best ACT: {short(best)}"
            if good
            else "No ACT policy placed a cube, so the final test has only SmolVLA."
        )
        policies = [best] * good + SMOLVLA
    policies = [
        str(Path(x).resolve().relative_to(ROOT)) if Path(x).is_absolute() else x.rstrip("/")
        for x in policies
    ]
    for x in policies:
        if not (ROOT / x / "config.json").exists():
            sys.exit(f"No policy in {x}")

    done = {(r["policy"], r["layout"], r["seconds"]) for r in results() if r["stage"] == a.stage}
    plan = []
    for n in range(1, layouts + 1):  # another order for each layout, the same after a restart
        order = list(policies)
        random.Random(f"{a.stage}{n}").shuffle(order)
        plan += [(x, n) for x in order]
    todo = [(x, n) for x, n in plan if (x, n, seconds) not in done]
    print(
        f"{len(plan) - len(todo)} of {len(plan)} runs done, about {len(todo) * (seconds / 60 + 1.5):.0f} minutes left. Quit any time, the next start continues here."
    )
    if todo:
        reference()
    for policy, n in todo:
        while True:
            print(f"\n=== {a.stage}: {short(policy)}, layout {n}, {seconds} s ===")
            place(n)
            ready()
            if run(a.stage, policy, n, seconds):
                break
    table([a.stage])


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. The next start continues here.")
