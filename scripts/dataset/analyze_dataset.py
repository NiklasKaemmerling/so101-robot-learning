"""Measure the stack_cubes recordings: every number and figure of docs/dataset.md.

Reads the original sessions and the cleaned copies and never writes to them. A session is judged in
the version that a training would use: the copy in ``cleaned/`` where there is one, otherwise the
original. Written are only

    results/dataset/sessions.csv   one row per session, with the verdict
    results/dataset/metrics.json   all other numbers
    docs/assets/dataset/*.png      the figures (needs matplotlib)

The work is done in four steps. The first and the third decode videos and take most of the time,
about 12 minutes in all on 8 cores. Their results are kept in ``--cache``: the next run takes 2.

    1. every frame of both cameras: repeated images, cubes, hands, light
    2. joints: grasps, misgrips, towers, phases, motion
    3. single frames: angle and place of the cube before a grasp and after a release
    4. start positions, consistency, effect of prepare_dataset.py, limits and verdicts

Kinematics, grasp detection, smoothness, light and hand detection come from check_quality.py. New
here are the camera model (pixels to cm on the table), the order of events and everything after it.

Usage:
    uv run --with matplotlib python scripts/dataset/analyze_dataset.py          # everything
    uv run python scripts/dataset/analyze_dataset.py --no-figures               # numbers only
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recording"))
import check_quality as cq
from check_quality import FPS, TABLE, find_cubes, find_sessions, hands_in, lowpass, runs, video_jobs
from clean_session import broken_frames, decode

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "data" / "stack_cubes"
CACHE_VERSION = 1
WORKERS = 6
COLOURS = ("red", "yellow", "green")  # also the order from bottom to top
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# --- sessions
NEVER_USED = ("s001", "s002", "s003", "s004")  # decided before: first try-outs, slow and hesitant
SHUFFLED = {f"s{i:03d}" for i in (*range(25, 31), *range(32, 37), *range(38, 44), 47, 48, 49, 51)}
FIRST_DAY = tuple(f"s{i:03d}" for i in range(5, 14))  # 25 Dec, the data of the first policies
# Failures shown on purpose, so they do not count against the session
ON_PURPOSE = {
    "s036": "wrong cube on the X at the start",
    "s038": "misgrips",
    "s039": "misgrips",
    "s040": "wrong towers",
    "s041": "misgrips",
    "s043": "crooked towers",
    "s045": "towers that fall only partly",
}

ROLES = {
    "s036": "wrong cube on the X, repaired",
    "s038": "misgrips and corrections",
    "s039": "misgrips and corrections",
    "s040": "wrong towers taken apart",
    "s041": "misgrips and corrections",
    "s042": "cubes close together, back right",
    "s043": "crooked towers repaired",
    "s045": "tower falls only partly",
    "s047": "cubes at the rim",
    "s048": "cubes between X and robot",
    "s049": "cubes stacked at the start",
    "s051": "red far away, green near",
}
# Light, from the notes of the session log and the images
LIGHT = {
    **dict.fromkeys([f"s{i:03d}" for i in range(5, 14)], "lamp, dark outside"),
    **dict.fromkeys(["s018", "s019"], "lamp, shutter open"),
    **dict.fromkeys(["s021", "s023"], "lamp and side lamp from the right"),
    "s024": "side lamp from the right, dimmer",
    "s025": "side lamp from the right, dimmest",
    "s026": "side lamp from the left, dimmest",
    "s027": "side lamp from the left, dimmer",
    "s028": "side lamp from the left",
    **dict.fromkeys(["s029", "s030", "s031"], "daylight, weak lamp"),
    **dict.fromkeys([f"s{i:03d}" for i in range(32, 36)], "daylight and bright lamp"),
    **dict.fromkeys([f"s{i:03d}" for i in range(36, 46)], "lamp, shutter open"),
    **dict.fromkeys(["s048", "s049", "s051"], "lamp, shutter closed"),
}
SIDE_LAMP = ("s025", "s026", "s027", "s028")
DAYLIGHT = tuple(f"s{i:03d}" for i in range(29, 36))
LIGHT_GROUPS = ("even lamp light", "side lamp, hard shadows", "daylight from one side")

# Checks made once on 29 and 30 Dec, by eye or with other programs. Noted here, not repeated.
SINGLE_CHECKS = {
    # random moments, phase judged by eye without knowing the result
    "phases": {"checked": 40, "same": 32, "same_or_next": 37},
    "angles": {"checked": 48},  # fits of fit_cube() against the image
    "robot_base": {"images": 48, "hands": 0},  # the ones with most skin colour over the base
    "random_images": {"sessions": 41, "overhead": 205, "wrist": 123, "hands_on_table": 0},
    "repairs": {
        "wrong cube on the X": 10,
        "wrong order": 8,
        "crooked tower": 9,
        "cube on another cube": 2,
    },
    # steps that worked according to the functions of label_eval.py, and the towers it does not see
    "label_eval": {"red": 397, "yellow": 424, "green": 414, "knock_over": 410},
    "label_eval_missed": {"all": 11, "s029": 0, "s030": 0, "s031": 0},
    "check_quality": {"holds": 1303, "carried": 1266, "placed": 1219},
    # prepare_dataset.py really run on the copy of s041, against prepared()
    "prepare_dataset": {"frames": 3324, "computed": 3324},
    # the commands on the page, run in a copy of the project, and their result against its sources
    "commands": {"episodes": 292, "frames": 335616, "minutes": 7, "gigabytes": 5.6},
    "merged": {"columns_that_differ": 0, "images": 916, "images_that_differ": 0},
    "sessions_rated_use_after_the_cuts": 41,  # by this script, run in that copy
    "training_steps_on_cpu": {"act": 3, "smolvla": 2},
}

# --- camera model, fitted once: the top faces of 78 cubes have to be equal squares (0.08 cm error),
# the scale and the place come from 346 grasps. The camera was never moved, so it holds for all.
EDGE = 2.83  # cm, edge of a cube in the scale of the arm
FOCAL, DISTORTION, TILT, HEIGHT = 792.65, -0.4735, 0.44641, 20.062  # px, k1, rad, edges
TURN, ORIGIN = 1.66205, (53.735, 5.945)  # camera in the robot frame: rad, cm
JOINT_ZERO = np.array([0, 0.27, -6.06, -1.70, 0.15, 0])  # degrees between LeRobot and the URDF
JAW_CENTRE = np.array([-0.759, -1.706, -0.949])  # between the jaws, in the gripper frame (cm)
TABLE_HEIGHT = 0.33
CROSS_PX = (316.0, 253.0)  # the X on the table


def role_of(session: str) -> str:
    return ROLES.get(session, "shuffled by hand" if session in SHUFFLED else "normal loop")


def light_group(session: str) -> str:
    return LIGHT_GROUPS[1 if session in SIDE_LAMP else 2 if session in DAYLIGHT else 0]


# ---------------------------------------------------------------- geometry
# Table coordinates in cm, seen from the overhead camera with the X as origin:
# right = image right, front = image down = away from the robot, height above the table.


def _rotation() -> np.ndarray:
    c, s = np.cos(TILT), np.sin(TILT)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _robot_frame(px: np.ndarray, height: float) -> np.ndarray:
    p = (np.asarray(px, float) - [320, 240]) / FOCAL
    q = p.copy()
    for _ in range(4):
        q = p / (1 + DISTORTION * (q**2).sum(-1, keepdims=True))
    ray = np.concatenate([q, np.ones(q.shape[:-1] + (1,))], -1) @ _rotation().T
    g = EDGE * ray[..., :2] / ray[..., 2:] * (HEIGHT + 1 - height / EDGE)
    c, s = np.cos(TURN), np.sin(TURN)
    return np.stack([c * g[..., 0] + s * g[..., 1], s * g[..., 0] - c * g[..., 1]], -1) + ORIGIN


CROSS = _robot_frame(np.array(CROSS_PX), 0.0)  # x forward, y to the image right
BASE = np.array([-CROSS[1], -CROSS[0]])  # the shoulder of the robot, in table coordinates


def to_table(px: np.ndarray, height: float) -> np.ndarray:
    """Pixels (640x480) of points at this height above the table -> right, front in cm."""
    return (_robot_frame(px, height) - CROSS)[..., ::-1]


def to_pixel(table: np.ndarray, height: float) -> np.ndarray:
    d = (np.asarray(table, float)[..., ::-1] + CROSS - ORIGIN) / EDGE
    c, s = np.cos(TURN), np.sin(TURN)
    g = np.stack([c * d[..., 0] + s * d[..., 1], s * d[..., 0] - c * d[..., 1]], -1)
    depth = np.full(g.shape[:-1] + (1,), HEIGHT + 1 - height / EDGE)
    ray = np.concatenate([g, depth], -1) @ _rotation()
    q = ray[..., :2] / ray[..., 2:]
    return q * (1 + DISTORTION * (q**2).sum(-1, keepdims=True)) * FOCAL + [320, 240]


def gripper_pose(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint angles -> point between the jaws (right, front, height), direction of the jaw axis on
    the table in degrees (modulo 180, 0 = to the right) and tilt against the vertical."""
    t = np.tile(np.eye(4), (len(q), 1, 1))
    for i, origin in enumerate(cq._JOINTS):
        a = np.deg2rad(q[:, i] + JOINT_ZERO[i])
        r = np.tile(np.eye(4), (len(q), 1, 1))
        r[:, 0, 0], r[:, 0, 1], r[:, 1, 0], r[:, 1, 1] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
        t = t @ origin @ r
    t = t @ cq._GRIPPER
    p = t[:, :3, 3] * 100 + t[:, :3, :3] @ JAW_CENTRE
    place = np.c_[p[:, 1] - CROSS[1], p[:, 0] - CROSS[0], p[:, 2] - TABLE_HEIGHT]
    axis = np.rad2deg(np.arctan2(t[:, 0, 1], t[:, 1, 1])) % 180
    return place, axis, np.rad2deg(np.arccos(np.clip(-t[:, 2, 2], -1, 1)))


def off_square(angle: np.ndarray) -> np.ndarray:
    """Difference between two directions of a square: -45 to 45 degrees."""
    return (np.asarray(angle) + 45) % 90 - 45


# ---------------------------------------------------------------- step 1: every video frame

# Over the robot base, where hands_in() of check_quality.py does not look (160x120 px)
BASE_REGION = (slice(0, 34), slice(52, 118))


def scan(job: tuple[Path, str, tuple]) -> Path:
    """Repeated images, cubes, hands and light of one episode of one camera."""
    out, key, (camera, *_, length) = job
    if out.exists() and str(np.load(out)["key"]) == key:
        return out
    import cv2

    os.nice(10)
    cv2.setNumThreads(1)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [np.array(TABLE)], 255)
    small_mask = np.zeros((240, 320), np.uint8)
    cv2.fillPoly(small_mask, [np.array(TABLE) // 2], 255)
    on_table = mask[::4, ::4] > 0
    change = np.full(length, np.nan, np.float32)
    cubes = np.full((length, 9), np.nan, np.float32)
    hands = np.zeros((length, 2), bool)
    skin = np.zeros((length, 34 * 66 // 8 + 1), np.uint8)
    light, before, frames = [], None, 0
    for i, rgb in decode(job[2]):
        frames += 1
        tiny = cv2.resize(rgb, (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)
        if before is not None:
            change[i] = np.abs(tiny - before).mean()
        before = tiny
        if camera == "overhead" and i % 2 == 0:
            img = rgb[..., ::-1].copy()
            cubes[i] = find_cubes(img, mask)[0]
            hands[i] = hands_in(img)
            half = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
            lightness, red, _ = cv2.split(
                cv2.cvtColor(cq.balance(half, small_mask)[0], cv2.COLOR_BGR2LAB)
            )
            pink = cv2.inRange(red, 128 + cq.SKIN_RED[0], 128 + cq.SKIN_RED[1])
            pink &= cv2.inRange(lightness, 40, 255)
            quarter = cv2.resize(pink, (160, 120), interpolation=cv2.INTER_AREA) >= 192
            skin[i] = np.packbits(quarter[BASE_REGION])
        if i % 30 == 0:
            grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            sample = rgb[::4, ::4]
            area = on_table if camera == "overhead" else np.ones_like(on_table)
            shade = grey[::4, ::4][area]
            light.append(
                [
                    *np.median(sample[area], 0),
                    (sample.min(2) >= 250).mean(),  # overexposed
                    (sample.max(2) <= 8).mean(),  # black
                    (shade < 0.7 * np.median(shade)).mean(),  # shadow or dark object on the table
                    cv2.Laplacian(grey, cv2.CV_32F).var(),  # sharpness
                ]
            )
    np.savez_compressed(
        out,
        key=key,
        frames=frames,
        damaged=broken_frames(job[2]),
        change=change,
        cubes=cubes,
        hands=hands,
        skin=skin,
        light=np.array(light, np.float32),
    )
    return out


def scan_all(roots: dict[str, Path], cache: Path) -> None:
    jobs = []
    for tag, root in roots.items():
        for camera in cq.CAMERAS:
            episodes = [j for j in video_jobs(root) if j[0] == camera]
            for e, job in enumerate(episodes):
                key = json.dumps([CACHE_VERSION, Path(job[1]).stat().st_mtime_ns, *job[2:]])
                jobs.append((cache / "frames" / f"{tag}_{e:03d}_{camera}.npz", key, job))
    (cache / "frames").mkdir(parents=True, exist_ok=True)
    jobs.sort(key=lambda j: -j[2][3])
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for n, _ in enumerate(pool.imap_unordered(scan, jobs), 1):
            if n % 50 == 0 or n == len(jobs):
                print(f"  videos: {n} of {len(jobs)}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- step 2: joints and events


@dataclass(eq=False)
class Episode:
    session: str
    number: int
    q: np.ndarray  # follower, degrees (gripper 0-100)
    a: np.ndarray  # leader
    sent: np.ndarray  # goal after the clamp
    ticks: np.ndarray  # raw.timestamps
    video: dict  # what scan() saw in the overhead camera
    x: np.ndarray = field(init=False)  # between the jaws: right, front, height
    axis: np.ndarray = field(init=False)
    tilt: np.ndarray = field(init=False)
    grip: np.ndarray = field(init=False)  # follower opening, low-passed
    speed: np.ndarray = field(init=False)
    keep: np.ndarray = field(init=False)  # False in standstill of 0.5 s and more
    rest_px: np.ndarray = field(init=False)  # where each cube last lay still (n, 3, 2)
    seen: np.ndarray = field(init=False)  # the frame in which that was seen (n, 3)
    covered: np.ndarray = field(init=False)  # only the front was visible: under another cube (n, 3)
    rest: list[np.ndarray] = field(init=False)  # the same in cm, for a cube on level 0, 1, 2

    def __post_init__(self) -> None:
        place, self.axis, self.tilt = gripper_pose(self.q)
        self.x = lowpass(place)
        self.grip = lowpass(self.q[:, 5:6])[:, 0]
        self.speed = np.linalg.norm(np.gradient(self.x, 1 / FPS, axis=0), axis=1)
        self.keep = cq.moving_frames(self.q, self.speed)
        self.rest_px, self.seen, self.covered = resting(self.video["cubes"])
        # 0.65: height of the centre of the coloured area, which is the top and a part of the side
        self.rest = [to_table(self.rest_px, (level + 0.65) * EDGE) for level in range(3)]

    @property
    def n(self) -> int:
        return len(self.q)

    def stands(self, frame: int, cube: int, level: int, base: int | None = None) -> bool:
        """Was the cube last seen on this level of the stack? ``base`` is the lowest cube there."""
        foot = np.zeros(2)
        if level and base is not None and self.seen[frame, base] >= 0:
            place = self.rest[0][frame, base]
            if np.hypot(*place) < ON_STACK:
                foot = place
        away = self.rest[level][frame, cube] - foot - LEVEL_PLACE[level]
        return bool(np.linalg.norm(away) < (2.6 if level else 3.3))

    def standing(self, frame: int) -> list[int]:
        """Cubes on the X from bottom to top, judged from the image alone.

        A cube behind the X looks like one on a higher level, so every level below must be filled:
        by a cube that is seen there, or by the one that belongs there if it is seen nowhere.
        """
        seen = [c for c in range(3) if self.seen[frame, c] >= 0]
        place = {c: self.rest[0][frame, c] for c in seen}
        foot, stack = np.zeros(2), []

        def off(level: int, cube: int) -> float:
            return np.linalg.norm(self.rest[level][frame, cube] - foot - LEVEL_PLACE[level])

        # the lowest cube: only its front is seen if another one stands on it, 1.5 cm further front
        for c in seen:
            foot = place[c] - [0, 1.5]
            others = [min(off(1, o), off(2, o)) for o in seen if o != c]
            if self.covered[frame, c] and np.hypot(*foot) < 3 and min(others, default=9) < 2.2:
                stack = [c]
                break
        else:
            near = min(seen, key=lambda c: np.hypot(*place[c]), default=None)
            foot = np.zeros(2)
            at_cross = near is not None and np.hypot(*place[near]) < 3
            # if red is seen nowhere and the cube fits the second level, red is hidden under it
            if at_cross and (near == 0 or 0 in seen or off(1, near) > 2.2):
                stack, foot = [near], place[near]
        for level in range(len(stack), 3):
            left = [c for c in seen if c not in stack]
            # 2.2 cm: further out it would fall off
            fits = {c: [off(k, c) for k in range(level, 3)] for c in left if level}
            if not level:  # nothing on the table at the X: is there something above it?
                fits = {c: [9.0, off(1, c), off(2, c)] for c in left}
            fits = {c: v for c, v in fits.items() if min(v) < 2.2}
            here = [c for c, v in fits.items() if int(np.argmin(v)) == 0]
            if here:
                stack.append(min(here, key=lambda c: fits[c][0]))
            elif fits and level not in seen and level not in stack:
                stack.append(level)  # hidden under the next one
            elif level and min((v[0] for v in fits.values()), default=9) < 2.2:
                stack.append(min(fits, key=lambda c: fits[c][0]))
            else:
                break
        return stack


COVERED_AREA = 600  # px: of a covered cube 200-500 px are seen, of a free one near the X over 900


def resting(cubes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Last place at which each cube was seen without motion for 0.2 s."""
    n = len(cubes)
    places = np.full((n, 3, 2), np.nan)
    seen = np.full((n, 3), -1)
    covered = np.zeros((n, 3), bool)
    even = np.arange(0, n, 2)
    for k in range(3):
        p = cubes[even, 3 * k : 3 * k + 2].astype(float)
        p[~(cubes[even, 3 * k + 2] > 200)] = np.nan
        if len(p) < 4:
            continue
        w = np.lib.stride_tricks.sliding_window_view(p, 4, axis=0)
        still = np.zeros(len(even), bool)
        still[3:] = (np.ptp(w, axis=-1) < 2.5).all(1)  # False for missing values
        centre = np.full((len(even), 2), np.nan)
        centre[3:] = np.median(w, axis=-1)
        small = cubes[even, 3 * k + 2] < COVERED_AREA
        last = np.maximum.accumulate(np.where(still, np.arange(len(even)), -1))
        known = last >= 0
        for offset in (0, 1):
            f = even[known] + offset
            inside = f < n
            places[f[inside], k] = centre[last[known]][inside]
            seen[f[inside], k] = even[last[known]][inside]
            covered[f[inside], k] = small[last[known]][inside]
    return places, seen, covered


def closings(grip: np.ndarray, drop: float = 3.0, speed: float = 8.0) -> list[tuple[int, int]]:
    """Movements that close the gripper by at least ``drop`` percent."""
    slope = np.gradient(grip, 1 / FPS)
    out: list[list[int]] = []
    for a, b in runs(slope < -speed):
        b = min(b, len(grip) - 1)
        while a > 0 and grip[a - 1] > grip[a]:
            a -= 1
        while b < len(grip) - 1 and grip[b + 1] < grip[b] - 0.02:
            b += 1
        if out and a - out[-1][1] <= 3 and grip[a] < grip[out[-1][1]] + 1:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if grip[a] - grip[b] >= drop]


MISGRIP_OPENING = 18.0  # the jaws closed at least to the width of a cube ...
MISGRIP_HEIGHT = 3.0  # ... this close to the table (cm) ...
MISGRIP_NEAR = 3.0  # ... and this close to a cube, but did not hold it
ON_STACK = 3.5  # cm around the X, as in check_quality.py
# Where the colour of a cube on level 0, 1, 2 is seen on average (cm from the X, 367-411 cubes each)
LEVEL_PLACE = np.array([[0.05, 0.0], [-0.1, -0.46], [-0.17, -0.54]])


def story(ep: Episode) -> list[dict]:
    """What happens in an episode, in order.

    kinds: hold (a cube is carried or moved a little), misgrip, knock (tower pushed over by the free
    gripper) and fall (a cube left the stack otherwise). ``stack`` is what stands on the X before.
    """
    closed = closings(ep.grip)
    holds = [
        (i, j)
        for i, j in cq.grasps(ep.q, ep.a)
        if (i <= 2 or any(i - 25 <= b <= i + 10 for _, b in closed)) and _hold(ep, i, j, [])
    ]
    holds = sorted(holds + _unnoticed(ep, closed, holds))
    free = np.ones(ep.n, bool)
    for i, j in holds:
        free[max(0, i - 5) : j + 10] = False
    events = [("hold", i, j) for i, j in holds]
    for a, b in closed:
        if any(i <= b + 20 and j > a for i, j in holds) or b >= ep.n - 30:
            continue
        away = np.linalg.norm(ep.rest[0][max(0, a - 2)] - ep.x[b, :2], axis=1)
        if (
            ep.grip[b] < MISGRIP_OPENING
            and ep.x[b, 2] < MISGRIP_HEIGHT
            and np.nanmin(np.append(away, 99)) < MISGRIP_NEAR
        ):
            events.append(("misgrip", a, b))
    near_cross = free & (np.hypot(*ep.x[:, :2].T) < 4.5) & (ep.x[:, 2] < 9.5) & (ep.speed > 4)
    events += [("pass", a, b) for a, b in runs(near_cross)]
    events.sort(key=lambda e: e[1])

    # the cubes are seen a few frames after the start; look before anything is moved
    limits = [i - 3 if i > 15 else j - 12 for kind, i, j in events if i > 15 or kind == "hold"]
    stack = ep.standing(max(0, min([60, ep.n - 1, *limits])))
    out: list[dict] = []
    since = 0  # frame since which the stack is as it is
    sweeps: list[tuple[int, int]] = []

    def lost(until: int, low: int) -> None:
        """The cubes from level ``low`` on are gone: pushed over by the free gripper or fallen?"""
        nonlocal stack, sweeps, since
        stood, moved = since, until  # last frame in which they stood, first in which they lay
        for level, c in enumerate(stack):
            for f in range(since + 1, until + 1):
                if ep.seen[f, c] > since + 6 and not ep.stands(f, c, level, stack[0]):
                    moved = min(moved, f)
                    stood = max(stood, ep.seen[f - 1, c])
                    break
        near = [s for s in sweeps if s[1] >= stood - 3 and s[0] < moved] or sweeps
        sweep = max(near, key=lambda s: ep.x[s[1] - 1, 0] - ep.x[s[0], 0], default=None)
        # the arm goes to the left of the tower first; else the tower fell when it was let go
        across = False
        if sweep is not None:
            across = ep.x[min(since, sweep[0]) : sweep[0] + 1, 0].min() < -2.4
        i, j = sweep if across else (stood, moved)
        if across and stack == [0, 2] and ep.seen[sweep[0], 1] < 0:
            stack = [0, 1, 2]  # yellow was hidden between them
        again = bool(out) and out[-1]["kind"] == "knock"  # a second push for the rest
        kind = "knock" if across and (len(stack) == 3 or again) else "fall"
        out.append({"kind": kind, "i": i, "j": j, "stack": list(stack), "left": stack[:low]})
        stack = stack[:low]
        since, sweeps = until, []

    def check_stack(until: int) -> None:
        nonlocal sweeps, since
        gone = [
            level
            for level, c in enumerate(stack)
            if ep.seen[until, c] > since + 6 and not ep.stands(until, c, level, stack[0])
        ]
        if gone and until > since:
            lost(until, min(gone))
        since, sweeps = until, []

    for n, (kind, i, j) in enumerate(events):
        if kind == "pass":
            sweeps.append((i, j))
            continue
        if kind == "misgrip":
            away = np.linalg.norm(ep.rest[0][max(0, i - 2)] - ep.x[j, :2], axis=1)
            if len(stack) < 3 or np.hypot(*ep.x[j, :2]) > 4.5:  # otherwise it prepares the push
                cube = int(np.nanargmin(away))
                out.append({"kind": "misgrip", "i": i, "j": j, "cube": cube, "stack": list(stack)})
            continue
        before = max(0, i - 12)
        kept = list(sweeps)
        check_stack(before)
        step = _hold(ep, i, j, stack)
        cube = step["cube"]
        if step["fell"]:
            low = stack.index(cube)
            if out and out[-1]["kind"] in ("knock", "fall") and out[-1]["left"] == stack:
                out[-1]["left"] = stack = stack[:low]  # pushed over too, but not far
            else:
                sweeps = kept
                lost(before, low)
        step["stood"] = len(stack)
        if step["taken"]:
            stack = stack[: stack.index(cube)]
        after = next((e[1] for e in events[n + 1 :] if e[0] == "hold"), ep.n) - 1
        rested = np.where(ep.seen[j : min(after, j + 120), cube] > j + 4)[0]
        if not step["on_stack"] and not step["cut"] and len(rested):
            # let go early, or the tower stands beside the X
            base = stack[0] if stack else None
            step["on_stack"] = ep.stands(j + rested[0], cube, len(stack), base)
        if step["on_stack"] and ep.x[j - 1, 2] < 0.4 * EDGE:
            stack = []  # put on the table: what is close to the X does not stand under it
        for c in range(cube):  # lower cubes that nobody moved: hidden, but on the X
            hidden = ep.seen[before, c] < 0 or ep.stands(before, c, c)
            if step["on_stack"] and c not in stack and len(stack) == c and hidden:
                stack = [*stack, c]
        step |= {"stack": list(stack), "level": len(stack)}
        step["right_order"] = cube == len(stack) and stack == list(range(len(stack)))
        out.append(step)
        if step["on_stack"] and not step["cut"]:
            stack = [*stack, cube]
        since, sweeps = j, []
    check_stack(ep.n - 1)
    out.sort(key=lambda s: s["i"])
    holds = [s for s in out if s["kind"] == "hold"]
    for s, following in zip_longest(holds, holds[1:]):
        # put down beside the stack to get at another cube; after a drop the same one is taken again
        other = following is not None and following["cube"] != s["cube"]
        low = ep.x[s["j"] - 1, 2] < 5  # let go from higher up it was lost
        s["aside"] = not s["on_stack"] and not s["cut"] and low and (s["from_cross"] or other)
    return out


def _unnoticed(ep: Episode, closed: list, holds: list) -> list[tuple[int, int]]:
    """Carried cubes that grasps() misses because the leader did not squeeze or because the cube
    was held at its edges, with the jaws further open. The camera decides."""
    out = []
    for a, b in closed:
        if not 12 < ep.grip[b] < 26 or any(i <= b + 20 and j > a for i, j in holds):
            continue
        j = b + 1
        while j < ep.n and abs(ep.grip[j] - ep.grip[b]) < 2.5:
            j += 1
        path = ep.x[b:j]
        if j - b < 15 or np.linalg.norm(path[-1] - path[0]) < 4 or np.ptp(path[:, 2]) < 3:
            continue
        before = max(0, a - 2)
        away = np.linalg.norm(ep.rest[0][before] - path[0, :2], axis=1)
        if not np.nanmin(np.append(away, 99)) < 3:
            continue
        cube = int(np.nanargmin(away))
        later = np.where(ep.seen[j : j + 120, cube] > j + 2)[0]
        if len(later):
            level = int(np.clip(round(path[-1, 2] / EDGE), 0, 2))
            now = j + later[0]
            moved = np.linalg.norm(ep.rest[0][now, cube] - ep.rest[0][before, cube])
            if moved > 3 and np.linalg.norm(ep.rest[level][now, cube] - path[-1, :2]) < 3:
                out.append((b, j))
    return out


def _hold(ep: Episode, i: int, j: int, stack: list[int]) -> dict | None:
    """Which cube was held, from where to where? None if there was no cube."""
    before = max(0, i - 12)
    start, end = ep.x[i], ep.x[j - 1]
    level0, level1 = (int(np.clip(round(z / EDGE), 0, 2)) for z in (start[2], end[2]))
    was = np.linalg.norm(ep.rest[level0][before] - start[:2], axis=1)
    was = np.where(np.isfinite(was), was, 99.0)
    then = np.full(3, 99.0)
    window = np.arange(min(j + 10, ep.n - 1), min(j + 120, ep.n))
    for c in range(3):
        ok = window[ep.seen[window, c] > j + 4]
        if len(ok):
            then[c] = np.linalg.norm(ep.rest[level1][ok[0], c] - end[:2])
    sure = min(was.min(), then.min()) < 3
    on_stack = np.hypot(*end[:2]) < ON_STACK
    cut = j >= ep.n - 3
    if not sure and (i <= 2 or not (on_stack or cut)):
        return None
    from_stack = np.hypot(*start[:2]) < ON_STACK
    if was.min() < 3 <= then.min():
        cost = was
    elif then.min() < 3 <= was.min():
        cost = then
    else:
        cost = np.minimum(was, 8) + np.minimum(then, 8)
    other = next((c for c in range(3) if c not in stack), None)
    cube = int(np.argmin(cost)) if sure else 2 if other is None else other
    taken = fell = False
    if cube in stack:
        # taken from the stack, or picked up beside it because it fell; else another one was meant
        taken = from_stack and start[2] > (stack.index(cube) - 0.5) * EDGE
        fell = not taken and (was[cube] < 3 or other is None)
        if not taken and not fell:
            cube = other
    return {
        "kind": "hold",
        "i": i,
        "j": j,
        "cube": cube,
        "taken": bool(taken),
        "fell": bool(fell),
        "carried": bool(np.linalg.norm(end - start) > 4 and np.ptp(ep.x[i:j, 2]) > 3),
        "on_stack": bool(on_stack),
        "cut": bool(cut),
        "open_start": i <= 2,
        "from_cross": bool(np.hypot(*start[:2]) < ON_STACK + 1),
        "sure": bool(sure),
    }


PHASES = (
    "approach",  # free gripper on the way to the next cube
    "grasp",  # from 3 cm before the place of closing until the cube is lifted 1 cm
    "transport",
    "place",  # within 3 cm of the place of release, before and after it
    "return",  # free gripper leaves the stack, or everything after the last event
    "knock-over",  # from leaving the finished tower until 0.3 s after the push
    "correction",  # after a failed closing, clearing the X, straightening a cube
    "standstill",  # 0.5 s and more without motion, in any of the others
)
APPROACH, GRASP, TRANSPORT, PLACE, RETURN, KNOCK, CORRECTION, STANDSTILL = range(8)
NEAR = 3.0  # cm


def phases(ep: Episode, events: list[dict]) -> np.ndarray:
    """Phase of every frame, without standstill (that is ``~ep.keep``). Adds the frames at which a
    phase starts to the events."""
    n, x = ep.n, ep.x
    phase = np.full(n, APPROACH)
    holds = [s for s in events if s["kind"] == "hold"]
    limits = [(0, 0), *((s["i"], s["j"]) for s in holds), (n, n)]
    for k, s in enumerate(holds, 1):
        i, j = s["i"], s["j"]
        before, after = limits[k - 1][1], limits[k + 1][0]
        far = np.linalg.norm(x[before:i] - x[i], axis=1) > NEAR
        s["near"] = int(before + np.where(far)[0].max(initial=-1) + 1)
        up = np.where(x[i:j, 2] > x[i, 2] + 1)[0]
        s["lift"] = int(i + up[0]) if len(up) else j
        if s["open_start"]:
            s["near"] = s["lift"] = 0
        far = np.linalg.norm(x[s["lift"] : j] - x[j - 1], axis=1) > NEAR
        s["down"] = j if s["cut"] else int(s["lift"] + np.where(far)[0].max(initial=-1) + 1)
        far = np.where(np.linalg.norm(x[j:after] - x[j - 1], axis=1) > NEAR)[0]
        s["leave"] = int(j + far[0]) if len(far) else after
    for k, s in enumerate(holds):
        if k + 1 < len(holds):
            ahead = holds[k + 1]
            goal = x[ahead["i"], :2]
            towards(phase, ep, s["leave"], ahead["near"], x[s["j"] - 1, :2], goal)
    last = events[-1] if events else None
    if last and last["kind"] == "hold" and not last["cut"]:  # the recording ends in between
        stack = [*last["stack"], last["cube"]] if last["on_stack"] else last["stack"]
        if len(stack) == 3:
            phase[last["leave"] :] = KNOCK
        else:
            goal = ep.rest[0][-1, min(set(range(3)) - set(stack))]
            towards(phase, ep, last["leave"], n, x[last["j"] - 1, :2], goal)
    elif last and last["kind"] == "fall":
        phase[last["j"] :] = RETURN
    for s in events:
        if s["kind"] != "knock":
            continue
        last = max((h["leave"] for h in holds if h["i"] < s["i"]), default=0)
        ahead = min((h["near"] for h in holds if h["i"] > s["i"]), default=n)
        s["from"], s["until"] = min(last, s["i"]), min(s["j"] + 9, ahead)
        phase[s["from"] : s["until"]] = KNOCK
        following = [h["i"] for h in holds if h["i"] > s["i"]]
        left = [c for c in range(3) if c not in s["left"]]
        goal = x[following[0], :2] if following else ep.rest[0][-1, left[0]]
        towards(phase, ep, s["until"], ahead, np.zeros(2), goal)
    for s in holds:
        whole = s["aside"] or not s["carried"]
        phase[s["near"] : s["lift"]] = GRASP
        phase[s["lift"] : s["down"]] = TRANSPORT
        phase[s["down"] : s["leave"]] = PLACE
        if whole:
            phase[s["near"] : s["leave"]] = CORRECTION
    failed = [(s["i"], s["j"]) for s in events if s["kind"] == "misgrip"]
    if starts_with_misgrip(ep, holds):
        failed.append((0, 0))
    for i, j in failed:
        ahead = min((h["near"] for h in holds if h["i"] > j), default=n)
        ahead = min([ahead, *(s["from"] for s in events if s["kind"] == "knock" and s["i"] > j)])
        far = np.where(np.linalg.norm(x[:i] - x[j], axis=1) > NEAR)[0].max(initial=-1) + 1
        phase[far:i] = np.where(phase[far:i] == CORRECTION, CORRECTION, GRASP)
        phase[i : max(ahead, j)] = CORRECTION
    return phase


def towards(
    phase: np.ndarray, ep: Episode, i: int, j: int, origin: np.ndarray, goal: np.ndarray
) -> None:
    """Free movement: return until the gripper is nearer to the goal than to the origin."""
    if i >= j:
        return
    phase[i:j] = RETURN
    path = ep.x[i:j, :2]
    back, ahead = (np.linalg.norm(path - p, axis=1) for p in (origin, goal))
    nearer = np.where(ahead < back)[0]  # none if the goal is unknown
    if len(nearer):
        phase[i + nearer[0] : j] = APPROACH


def starts_with_misgrip(ep: Episode, holds: list[dict]) -> bool:
    """The copies of deliberate misgrips start with the gripper closed beside the cube."""
    start = slice(0, 12)
    return bool(
        holds
        and not holds[0]["open_start"]
        and holds[0]["i"] < 240
        and np.median(ep.grip[start]) < 8
        and np.median(ep.x[start, 2]) < 2.5
        # near a cube that is grasped next, not in the rest pose
        and min(np.linalg.norm(ep.x[0] - ep.x[h["i"]]) for h in holds[:2]) < 8
    )


# ---------------------------------------------------------------- step 3: single frames

PATCH, SCALE = 3.2, 20.0  # half the size of the patch around a cube in cm, pixels per cm
ANGLES = np.deg2rad(np.arange(0, 90, 2))
WRIST_TIMES = (30, 15, 0)  # frames before the jaws start to close
# HSV limits on the balanced image; wider than in find_cubes(), because the place is known
COLOUR_LIMITS = (
    (((0, 90, 50), (8, 255, 255)), ((160, 90, 50), (180, 255, 255))),
    (((10, 60, 90), (34, 255, 255)),),
    (((45, 50, 15), (100, 255, 190)),),
)


def frames_at(job: tuple, wanted: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Single images (BGR) of an episode. Every second frame is a keyframe, so seeking is cheap."""
    import av

    av.logging.set_level(av.logging.ERROR)
    _, path, start, length = job
    with av.open(path) as container:
        stream = container.streams.video[0]
        for i in sorted(set(wanted)):
            container.seek(int(max(0, start + (i - 2) / FPS) / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                k = round((frame.time - start) * FPS)
                if k >= min(i, length - 1):
                    yield i, frame.to_ndarray(format="bgr24")
                    break


def colour_mask(img: np.ndarray, cube: int, white: np.ndarray) -> np.ndarray:
    import cv2

    balanced = np.clip(img * (cq.TABLE_WHITE / np.maximum(white, 1)), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)
    return np.any([cv2.inRange(hsv, low, high) > 0 for low, high in COLOUR_LIMITS[cube]], axis=0)


@lru_cache(1)
def square_templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points on the sides of a cube face (cm) for every angle and place, and the normals."""
    steps = np.arange(-0.9, 0.9 + 1e-6, 0.15)
    places = np.array([[a, b] for a in steps for b in steps])
    along = np.linspace(-0.42, 0.42, 13)[:, None]
    points = np.zeros((len(ANGLES), len(places), 4, len(along), 2))
    normals = np.zeros((len(ANGLES), 4, 2))
    for i, angle in enumerate(ANGLES):
        for k in range(4):
            n = np.array([np.cos(angle + k * np.pi / 2), np.sin(angle + k * np.pi / 2)])
            normals[i, k] = n
            side = EDGE * (0.5 * n + along * np.array([-n[1], n[0]]))
            points[i, :, k] = places[:, None] + side
    return points, normals, places


def fit_cube(
    img: np.ndarray, px: np.ndarray, cube: int, level: int, white: np.ndarray
) -> list[float]:
    """Place (cm) and rotation (degrees, modulo 90) of the top face of a cube seen near ``px``.

    The surroundings are drawn as seen from straight above, then a square of the known size is
    moved and turned until its sides lie on edges of the image and the colour fills it.
    Also returned: how clear the fit is, and the mean colour of the face (BGR)."""
    import cv2

    centre = to_table(px, (level + 0.65) * EDGE)
    n = int(2 * PATCH * SCALE)
    corners = np.array([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]], np.float32)
    seen_at = to_pixel(corners / SCALE - PATCH + centre, (level + 1) * EDGE).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(corners, seen_at)
    patch = cv2.warpPerspective(img, matrix, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    smooth = cv2.GaussianBlur(patch, (5, 5), 0).astype(np.float32)
    gx, gy = (cv2.Sobel(smooth, cv2.CV_32F, dx, 1 - dx, scale=1 / 8) for dx in (1, 0))
    points, normals, places = square_templates()
    at = np.clip(np.round((points + PATCH) * SCALE).astype(int), 0, n - 1)
    nx, ny = (normals[:, None, :, None, k, None] for k in (0, 1))
    edge = np.abs(gx[at[..., 1], at[..., 0]] * nx + gy[at[..., 1], at[..., 0]] * ny).max(-1)
    sides = np.minimum(edge, 25).mean(3)  # one strong edge must not decide alone
    score = (sides.mean(2) + np.sort(sides, 2)[..., :2].mean(2)) / 20
    grid = np.stack(np.meshgrid(*[np.linspace(-0.36, 0.36, 5) * EDGE] * 2), -1).reshape(-1, 2)
    c, s = np.cos(ANGLES), np.sin(ANGLES)
    inside = np.stack(
        [np.outer(c, grid[:, 0]) - np.outer(s, grid[:, 1])]
        + [np.outer(s, grid[:, 0]) + np.outer(c, grid[:, 1])],
        -1,
    )
    at = np.round((places[None, :, None] + inside[:, None] + PATCH) * SCALE).astype(int)
    at = np.clip(at, 0, n - 1)
    filled = colour_mask(patch, cube, white)[at[..., 1], at[..., 0]].mean(2)
    score = score + 2 * filled
    i, k = np.unravel_index(np.argmax(score), score.shape)
    apart = np.abs(np.arange(len(ANGLES)) - i)
    others = score.max(1)[np.minimum(apart, len(ANGLES) - apart) > 5].max()
    face = patch[at[i, k, :, 1], at[i, k, :, 0]].mean(0)
    clear = score[i, k] - others
    return [*(centre + places[k]), np.rad2deg(ANGLES[i]), clear, filled[i, k], *face]


def wishes(ep: Episode, events: list[dict]) -> dict:
    """Which frames of an episode are looked at in step 3, and what for."""
    out: dict[str, list] = {"before": [], "after": [], "wrist": [], "empty": []}
    closed = closings(ep.grip)
    areas = np.repeat(ep.video["cubes"][::2, 2::3], 2, axis=0)[: ep.n]
    changes = [s["i"] for s in events if s["kind"] in ("knock", "fall")]
    for k, s in enumerate(events):
        if s["kind"] != "hold":
            continue
        i, j, cube = s["i"], s["j"], s["cube"]
        level = int(np.clip(round(ep.x[i, 2] / EDGE), 0, 2))
        at = max(0, i - 12)
        seen = ep.seen[at, cube]
        px = ep.rest_px[at, cube]
        near = seen >= 0 and np.linalg.norm(ep.rest[level][at, cube] - ep.x[i, :2]) < 3
        if near and not s["open_start"]:
            # the last clear view: the arm covers little of the cube, it moved less than 1 cm since
            place = ep.rest[level][: at + 1, cube]
            still = np.where(np.linalg.norm(place - place[-1], axis=1) < 1)[0]
            still = still[(ep.seen[still, cube] == still) & (still > at - 600)]
            best = int(seen)
            if len(still):
                full = areas[still, cube] >= 0.9 * np.quantile(areas[still, cube], 0.95)
                best = int(still[full][-1])
            px = ep.rest_px[best, cube]
            out["before"].append((k, best, cube, level, *map(float, px)))
        if not s["open_start"]:
            start = max((a for a, b in closed if i - 25 <= b <= i + 10), default=i)
            out["wrist"] += [(k, max(0, int(start) - d), cube, d) for d in WRIST_TIMES]
        if s["on_stack"] and not s["cut"]:
            later = [h["near"] for h in events if h["kind"] == "hold" and h["i"] > i]
            until = min([ep.n, j + 150, *later, *(c for c in changes if c >= j)])
            window = np.arange(j + 6, until)
            window = window[(ep.seen[window, cube] > j + 4) & (window % 2 == 0)]
            if len(window):  # the frame in which the arm covers least of it
                f = int(window[np.argmax(areas[window, cube])])
                out["after"].append((k, f, cube, s["level"], *map(float, ep.rest_px[f, cube])))
    # the table for light and camera position, if possible with nothing on or near the X
    away = np.hypot(*ep.x[:, :2].T) > 12
    empty = away.copy()
    for c in range(3):
        empty &= ~(np.hypot(*ep.rest[0][:, c].T) < 6) & (ep.seen[:, c] >= 0)
    free = np.where(empty if empty.any() else away)[0]
    if len(free):
        out["empty"] = [int(f) for f in free[np.linspace(0, len(free) - 1, 5).astype(int)]]
    return out


def look(job: tuple) -> Path:
    """Decode the frames of ``wishes`` and measure them."""
    out, key, videos, wish = job
    if out.exists() and str(np.load(out)["key"]) == key:
        return out
    import cv2

    os.nice(10)
    cv2.setNumThreads(1)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [np.array(TABLE)], 255)
    wanted = [w[1] for name in ("before", "after") for w in wish[name]] + wish["empty"]
    images = dict(frames_at(videos["overhead"], wanted))
    found = {}
    for name in ("before", "after"):
        rows = []
        for k, f, cube, level, *px in wish[name]:
            white = np.median(images[f][::4, ::4][mask[::4, ::4] > 0], axis=0)
            rows.append([k, f, *fit_cube(images[f], np.array(px), cube, level, white), *white])
        found[name] = np.array(rows, float).reshape(-1, 13)
    empty = [images[f] for f in wish["empty"]]
    background = np.median(empty, axis=0).astype(np.uint8) if empty else np.zeros((0, 0, 3), "u1")
    images = dict(frames_at(videos["wrist"], [w[1] for w in wish["wrist"]]))
    rows = []
    for k, f, cube, before in wish["wrist"]:
        img = images[f]
        sample = img[::4, ::4].reshape(-1, 3).astype(int)
        grey = np.ptp(sample, 1) < 0.25 * sample.max(1)  # the table, not the cubes
        white = np.median(sample[grey & (sample.max(1) > 60)], axis=0) if grey.any() else [150] * 3
        small = cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA)
        area = [colour_mask(small, c, np.asarray(white, float)).mean() for c in range(3)]
        rows.append([k, before, cube, *area])
    np.savez_compressed(
        out,
        key=key,
        background=background,
        wrist=np.array(rows, float).reshape(-1, 6),
        **found,
    )
    return out


def look_all(jobs: list[tuple]) -> None:
    jobs = sorted(jobs, key=lambda j: -len(j[3]["wrist"]))
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for n, _ in enumerate(pool.imap_unordered(look, jobs), 1):
            if n % 100 == 0 or n == len(jobs):
                print(f"  single frames: {n} of {len(jobs)}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- one row per grasp and per push

STRAIGHT, OBLIQUE = 10, 20  # degrees between the jaws and the faces of the cube
CLEAR = 0.1  # below this the rotation of the cube is not certain (checked by eye on 48 cases)


def motion(ep: Episode, i: int, j: int) -> dict:
    """Quality of the movement in [i, j), without standstill, as in check_quality.py."""
    k, path = ep.keep[i:j], ep.x[i:j]
    v = ep.speed[i:j][k]
    if len(v) < 12:
        return {}
    acceleration = np.linalg.norm(
        np.gradient(np.gradient(path, 1 / FPS, axis=0), 1 / FPS, axis=0), axis=1
    )
    return {
        "seconds": k.sum() / FPS,
        "distance": np.linalg.norm(path[k][-1, :2] - path[k][0, :2]),
        "z": path[-1, 2],
        "sparc": cq.sparc(v),
        "ldlj": cq.ldlj(v),
        "sub": cq.count_peaks(v, max(0.1 * v.max(), 1.0)),
        "speed": v.mean(),
        "peak_speed": v.max(),
        "peak_acceleration": acceleration[k].max(),
        "efficiency": straightness(path),
    }


def straightness(path: np.ndarray) -> float:
    """Straight distance divided by the length of the path: 1 = straight line."""
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    return float(np.linalg.norm(path[-1] - path[0]) / length) if length > 1 else np.nan


def grasp_rows(ep: Episode, events: list[dict], pictures: dict) -> list[dict]:
    """One row per hold: start place, approach, grasp, transport and place."""
    closed = closings(ep.grip)
    before = {int(r[0]): r for r in pictures["before"]}
    after = {int(r[0]): r for r in pictures["after"]}
    wrist = {(int(r[0]), int(r[1])): r[3 + int(r[2])] for r in pictures["wrist"]}
    holds = [s for s in events if s["kind"] == "hold"]
    deliberate = starts_with_misgrip(ep, holds)
    tower: dict[int, np.ndarray] = {}
    rows, tries, free_since, dropped, since = [], 0, 0, -1, -1
    for k, s in enumerate(events):
        if s["kind"] in ("knock", "fall"):
            tower = {level: v for level, v in tower.items() if level < len(s["left"])}
            tries, dropped, since = 0, -1, s["j"]
            free_since = s["until"] if s["kind"] == "knock" else max(free_since, s["j"])
            continue
        if s["kind"] == "misgrip":
            tries += 1
            continue
        i, j, cube = s["i"], s["j"], s["cube"]
        row = {"session": ep.session, "episode": ep.number, "k": k, "t": i / FPS, "cube": cube}
        row |= {"i": i, "j": j}
        names = ("carried", "on_stack", "cut", "open_start", "aside", "taken", "stood", "level")
        names += ("right_order",)
        row |= {name: s[name] for name in names}
        row["handling_s"] = (s["leave"] - min(free_since, i)) / FPS
        row["start_level"] = int(np.clip(round(ep.x[i, 2] / EDGE), 0, 2))
        row["axis"] = ep.axis[i]
        row["tries"] = tries
        row["again"] = dropped == cube  # it was dropped just before
        row["shown_misgrip"] = deliberate and s is holds[0]
        # an attempt that did not hold the cube: neither carried nor put on the stack
        row["slipped"] = not s["carried"] and not s["on_stack"] and not s["cut"]
        row["dropped"] = s["carried"] and not s["on_stack"] and not s["aside"] and not s["cut"]
        place, axis = ep.x[i], np.deg2rad(ep.axis[i])
        row |= {"right": place[0], "front": place[1], "from": "gripper"}
        start = max((a for a, b in closed if i - 25 <= b <= i + 10), default=i)
        if k in before:
            _, _, x, y, angle, clear, *face = before[k]
            row |= {"right": x, "front": y, "from": "camera", "turn": angle, "clear": clear}
            row |= dict(
                zip(("b", "g", "r", "white_b", "white_g", "white_r"), face[1:], strict=True)
            )
            offset = place[:2] - [x, y]
            jaws = np.array([np.cos(axis), np.sin(axis)])
            row["offset_jaws"] = offset @ jaws  # along the closing direction
            row["offset_side"] = offset @ [-jaws[1], jaws[0]]
            if clear > CLEAR:
                row["angle"] = abs(off_square(np.rad2deg(axis) - angle))
        if row["start_level"] == 0 and not s["open_start"]:
            here = np.array([row["right"], row["front"]])
            others = [c for c in range(3) if c != cube and c not in s["stack"]]
            others = lying(ep, events, k, max(0, i - 12), since)[others]
            gaps = np.linalg.norm(others - here, axis=1) if len(others) else np.array([np.nan])
            row["nearest"] = np.nan if np.isnan(gaps).all() else np.nanmin(gaps)
            row["rim"] = to_rim(here)
            row["stack_height"] = len(s["stack"])
        if not s["open_start"]:
            row |= {"height": place[2], "tilt": ep.tilt[i], "roll": ep.q[i, 4]}
            row["opening"] = ep.grip[max(0, start - 30) : start + 1].max()
            row["held"] = np.median(ep.grip[i : min(i + 15, j)])
            row["squeeze"] = np.median(ep.q[i:j, 5] - ep.a[i:j, 5])
            a = min(free_since, s["near"])
            row["approach_s"] = (s["near"] - a) / FPS
            if s["near"] - a > 5:
                row["approach_efficiency"] = straightness(ep.x[a : s["near"] + 1])
            window = slice(max(a, start - 90), max(start, 1))
            row["hesitation_s"] = (ep.speed[window] < 1).sum() / FPS
            row["near_s"] = max(0, start - s["near"]) / FPS
            row["grasp_s"] = (s["lift"] - s["near"]) / FPS
            row["to_lift_s"] = row["approach_s"] + row["grasp_s"]
            for t in WRIST_TIMES:
                row[f"wrist_{t}"] = wrist.get((k, t), np.nan)
            seen = ep.video["cubes"][: ep.n : 2, 3 * cube + 2] > 200
            window = seen[max(0, start - 30) // 2 : max(1, start // 2)]
            row["overhead_visible"] = window.mean() if len(window) else np.nan
        if not s["cut"]:
            row["place_s"] = (s["leave"] - s["down"]) / FPS
            row |= {"end_right": ep.x[j - 1, 0], "end_front": ep.x[j - 1, 1]}
            row["end_height"] = ep.x[j - 1, 2]
        row["transport_s"] = (s["down"] - s["lift"]) / FPS
        if s["carried"] and not s["cut"] and not s["open_start"]:
            row |= motion(ep, i, j)
        if s["on_stack"] and not s["cut"]:
            tower = {level: v for level, v in tower.items() if level < s["level"]}
            if k in after:
                _, _, x, y, angle, clear, *_ = after[k]
                row |= {"put_right": x, "put_front": y, "put_turn": angle, "put_clear": clear}
                below = tower.get(s["level"] - 1)
                if below is not None:
                    row |= {"on_right": x - below[0], "on_front": y - below[1]}
                if s["level"] == 2 and 0 in tower:
                    lean = np.hypot(x - tower[0][0], y - tower[0][1])
                    row["lean"] = np.rad2deg(np.arctan(lean / (2 * EDGE)))
                tower[s["level"]] = np.array([x, y])
        # did it stay where it was put, until the next step?
        fallen = next((e for e in events[k + 1 :] if e["kind"] != "misgrip"), None)
        row["fell"] = bool(
            fallen and fallen["kind"] == "fall" and s["on_stack"] and cube not in fallen["left"]
        )
        rows.append(row)
        tries = tries + 1 if row["slipped"] else 0
        dropped = cube if row["dropped"] else -1
        free_since = s["leave"]
    return rows


@lru_cache(1)
def table_outline() -> np.ndarray:
    """The white table inside the cardboard, in cm."""
    return to_table(np.array(TABLE, float), 0.0)


def to_rim(place: np.ndarray) -> float:
    """Distance to the rim of the table in cm, negative outside."""
    import cv2

    outline = table_outline().astype(np.float32)[:, None]
    return float(cv2.pointPolygonTest(outline, tuple(map(float, place)), True))


def lying(ep: Episode, events: list[dict], k: int, at: int, since: int) -> np.ndarray:
    """Places of the cubes on the table at frame ``at``. Green reflects the lamp in some places
    and is not recognised there; then the place where it is grasped next is used."""
    out = np.full((3, 2), np.nan)
    for c in range(3):
        if ep.seen[at, c] > since:
            out[c] = ep.rest[0][at, c]
            continue
        for s in events[k:]:
            if s["kind"] in ("knock", "fall"):
                break
            if s["kind"] == "hold" and s["cube"] == c:
                if ep.x[s["i"], 2] < EDGE / 2 and not s["open_start"]:
                    out[c] = ep.x[s["i"], :2]
                break
    return out


def layout_rows(ep: Episode, events: list[dict]) -> list[dict]:
    """Places of all three cubes at the start of every round, before red is touched."""
    rows, pushed, since = [], False, -1
    for k, s in enumerate(events):
        if s["kind"] in ("knock", "fall"):
            pushed, since = s["kind"] == "knock" and not s["left"], s["j"]
            continue
        first = s["kind"] == "hold" and s["cube"] == 0 and not s["stack"] and not s["open_start"]
        if first and s["carried"] and s["on_stack"]:
            places = lying(ep, events, k, max(0, s["i"] - 12), since)
            row = {"session": ep.session, "episode": ep.number, "t": s["i"] / FPS, "pushed": pushed}
            for c, name in enumerate("ryg"):
                row |= {f"{name}_right": places[c, 0], f"{name}_front": places[c, 1]}
            rows.append(row)
        if s["kind"] == "hold":
            pushed = False
    return rows


def push_rows(ep: Episode, events: list[dict]) -> list[dict]:
    """One row per push of the free gripper against the tower."""
    rows = []
    for k, s in enumerate(events):
        if s["kind"] not in ("knock", "fall"):
            continue
        i, j = s["i"], s["j"]
        row = {"session": ep.session, "episode": ep.number, "k": k, "t": i / FPS, "kind": s["kind"]}
        row |= {"standing": len(s["stack"]), "left": len(s["left"])}
        later = [h["near"] for h in events if h["kind"] == "hold" and h["i"] > i]
        at = min([ep.n - 1, j + 150, *later])
        if s["kind"] == "knock":
            step = ep.x[max(i, j - 1), :2] - ep.x[i, :2]
            row["direction"] = np.rad2deg(np.arctan2(-step[1], step[0]))  # 0 = right, 90 = back
            row["peak_speed"] = ep.speed[i:j].max()
            row["height"] = np.median(ep.x[i:j, 2])
            row["seconds"] = (s["until"] - s["from"]) / FPS
        places = lying(ep, events, k + 1, at, j)
        for c in set(s["stack"]) - set(s["left"]):
            row |= {f"right_{c}": places[c, 0], f"front_{c}": places[c, 1]}
        rows.append(row)
    return rows


# ---------------------------------------------------------------- rounds and corrections


def repairs(s: dict) -> bool:
    """Is a cube taken off a wrong or crooked tower? Not meant are a cube that is already in the
    gripper at the start and a red one that lies beside the X and is moved onto it."""
    if s["kind"] != "hold" or s["cut"]:
        return False
    only_red = s["cube"] == 0 and s["stood"] == 1
    return s["aside"] or (s["taken"] and not s["open_start"] and not only_red)


def round_rows(ep: Episode, events: list[dict]) -> list[dict]:
    """One row per round, from one push of a complete tower to the next. The last row of an episode
    is what was not finished."""

    def fresh() -> dict:
        names = ("failed", "drops", "falls", "repairs", "pushes")
        return {"session": ep.session, "episode": ep.number, **dict.fromkeys(names, 0)}

    holds = [s for s in events if s["kind"] == "hold"]
    rows, row, since, placed = [], fresh(), None, set()
    row["repairs"] = int(starts_with_misgrip(ep, holds))
    for s in events:
        if s["kind"] == "misgrip":
            row["failed"] += 1
        elif s["kind"] == "fall":
            row["falls"] += 1
        elif s["kind"] == "knock":
            row["pushes"] += 1
            if not s["left"]:
                seconds = np.nan if since is None else (s["until"] - since) / FPS
                row |= {"t": s["until"] / FPS, "seconds": seconds}
                rows.append(row | {"finished": True, "whole": placed == {0, 1, 2}})
                row, since, placed = fresh(), s["until"], set()
        elif repairs(s):
            row["repairs"] += 1
        elif not s["cut"]:
            row["failed"] += not s["carried"] and not s["on_stack"]
            row["drops"] += s["carried"] and not s["on_stack"]
            if s["on_stack"]:
                placed.add(s["cube"])
    return [*rows, row | {"finished": False, "whole": False}]


def correction_rows(ep: Episode, events: list[dict]) -> list[dict]:
    """Every failure and what follows: how long until it was solved, and did something else fail
    on the way? ``solved`` is False if the recording (or the piece of the copy) ends before.
    ``tries``: failed closings in a row, for a wrong tower the cubes that were moved."""
    rows = []
    holds = [s for s in events if s["kind"] == "hold"]

    def failure(s: dict) -> bool:
        if s["kind"] != "hold":
            return s["kind"] in ("misgrip", "fall")
        return not (s["on_stack"] or s["cut"] or (s["carried"] and s["aside"]))

    def add(kind: str, start: int, end: int | None, tries: int, shown: bool) -> None:
        row = {"session": ep.session, "episode": ep.number, "kind": kind, "t": start / FPS}
        row |= {"tries": tries, "on_purpose": shown, "solved": end is not None}
        more = end is not None and any(failure(s) and start < s["j"] < end for s in events)
        row["clean"] = end is not None and not more
        rows.append(row | {"seconds": np.nan if end is None else (end - start) / FPS})

    shown = starts_with_misgrip(ep, holds)
    first, tries = (0, 1) if shown else (None, 0)
    for k, s in enumerate(events):
        hold = s["kind"] == "hold"
        lost = hold and not s["on_stack"] and not s["cut"]
        if s["kind"] == "misgrip" or (lost and not s["carried"]):
            first = s["j"] if first is None else first
            tries += 1
        elif hold and first is not None:
            add("failed grasp", first, s["lift"], tries, shown)
            first, tries, shown = None, 0, False
        if lost and s["carried"] and not s["aside"]:
            again = (h for h in events[k + 1 :] if h["kind"] == "hold" and h["cube"] == s["cube"])
            end = next((h["leave"] for h in again if h["on_stack"]), None)
            add("drop", s["j"], end, 1, False)
        if s["kind"] == "fall":
            later = (h for h in events[k + 1 :] if h["kind"] == "hold" and h["on_stack"])
            end = next((h["leave"] for h in later if h["level"] + 1 >= len(s["stack"])), None)
            add("collapse", s["j"], end, 1, ep.session == "s045")
    if first is not None:
        add("failed grasp", first, None, tries, shown)
    moved = [k for k, s in enumerate(events) if repairs(s)]
    if moved:  # a wrong or crooked tower: until the next cube stands where it belongs
        later = (h for h in events[moved[-1] + 1 :] if h["kind"] == "hold" and h["on_stack"])
        end = next((h["leave"] for h in later if h["right_order"] and not h["cut"]), None)
        add("wrong or crooked tower", events[moved[0]]["near"], end, len(moved), True)
    return rows


# ---------------------------------------------------------------- prepare_dataset.py, simulated


def prepared(d: dict, trim_start: float, trim_end: float, threshold: float) -> np.ndarray:
    """What prepare_dataset.py does to every frame: 0 kept, 1 trimmed, 2 dropped as idle."""
    from prepare_dataset import idle_mask

    n, episode = len(d["q"]), d["episode_index"]
    joints = np.concatenate([d["q"], d["a"]], 1).astype(np.float32)
    out = np.ones(n, int)
    for e in np.unique(episode):
        rows = np.where(episode == e)[0]
        start = rows[0] + (round(trim_start * FPS) if e else 0)
        end = min(rows[-1] + 1, n - round(trim_end * FPS))
        if start < end:
            out[start:end] = 2 * idle_mask(joints[start:end], round(0.3 * FPS), threshold)
    return out


def chunk_effect(d: dict, state: np.ndarray, sizes: dict[str, int]) -> dict:
    """Jumps that removed frames leave behind, and what they do to the action chunks."""
    kept = np.where(state == 0)[0]
    episode = d["episode_index"][kept]
    same = np.diff(episode) == 0
    gap = (np.diff(kept) > 1) & same
    step = np.abs(np.diff(d["q"][kept], axis=0)).max(1)
    out = {"kept": len(kept), "gaps": int(gap.sum()), "max_step": step[gap].max(initial=0.0)}
    out["episodes"] = len(np.unique(episode))
    before = np.concatenate([[0], np.cumsum(gap)])  # gaps up to each kept frame
    last = np.searchsorted(episode, episode, side="right") - 1  # last frame of the episode
    index = np.arange(len(kept))
    for name, size in sizes.items():
        end = np.minimum(index + size - 1, last)
        out[f"{name}_over_gap"] = int((before[end] > before[index]).sum())
        out[f"{name}_incomplete"] = int((index + size - 1 > last).sum())
    return out


@lru_cache(1)
def chunk_sizes() -> dict[str, int]:
    """Actions that ACT and SmolVLA predict at once, from their configuration in LeRobot."""
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    configs = {"act": ACTConfig(device="cpu"), "smolvla": SmolVLAConfig(device="cpu")}
    return {name: config.chunk_size for name, config in configs.items()}


VARIANTS = {  # trim start (s), trim end (s), idle threshold
    "default": (1.0, 10.0, 0.2),
    "trims only": (1.0, 10.0, 0.0),
    "strict": (1.0, 10.0, 1.0),
    "no trims, idle off": (0.0, 0.0, 0.0),
    "no trims": (0.0, 0.0, 0.2),
    "no trims, strict": (0.0, 0.0, 1.0),
}


def segment_starts(root: Path, d: dict) -> list[dict]:
    """Does the arm jump where a new segment begins? Original recordings only."""
    rows, episode = [], d["episode_index"]
    log = (root / "raw" / "episodes.jsonl").read_text().splitlines()
    begin = [json.loads(line)["monotonic_s"] for line in log]
    for e in np.unique(episode)[1:]:
        k = np.where(episode == e)[0][:45]
        ticks = d["ticks"][:, TICK]  # seconds since the segment began
        apart = np.abs(d["a"][k] - d["q"][k])[:, :5].max(1)  # leader and follower, degrees
        far = np.where(apart > 15)[0]
        catching_up = bool(len(far)) and far[0] < 6
        rows.append(
            {
                "pause": begin[e] + ticks[k[0]] - begin[e - 1] - ticks[k[0] - 1],
                "apart": apart[:10].max(),
                "seconds": (far[-1] + 1) / FPS if catching_up else 0.0,
                "jump": np.abs(d["q"][k[0]] - d["q"][k[0] - 1]).max(),
            }
        )
    return rows


# ---------------------------------------------------------------- the datasets themselves

COLUMNS = ["episode_index", "index", "frame_index", "timestamp"]
COLUMNS += ["observation.state", "action", "raw.action_sent", "raw.timestamps"]
# columns of raw.timestamps
TICK, STATE_READ, OVERHEAD, OVERHEAD_SEQ, WRIST, WRIST_SEQ = 0, 1, 7, 10, 11, 14


def load(root: Path) -> dict[str, np.ndarray]:
    files = sorted((root / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=COLUMNS) for f in files]).sort_values("index")
    names = ("q", "a", "sent", "ticks")
    out = {k: np.stack(df[c]).astype(float) for k, c in zip(names, COLUMNS[4:], strict=True)}
    return out | {c: df[c].to_numpy().ravel() for c in COLUMNS[:4]}


def technical(root: Path, d: dict[str, np.ndarray]) -> dict:
    """Part A: are rows, videos and clocks consistent?"""
    import av

    info = json.loads((root / "meta" / "info.json").read_text())
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    lengths = pd.concat([pd.read_parquet(f, columns=["episode_index", "length"]) for f in files])
    n, episode = len(d["q"]), d["episode_index"]
    frames, formats = dict.fromkeys(cq.CAMERAS, 0), []
    for path in sorted((root / "videos").rglob("*.mp4")):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            frames[path.parts[-3].rsplit(".", 1)[-1]] += stream.frames
            formats.append((stream.codec_context.name, stream.width, stream.height))
    same = np.diff(episode) == 0
    ticks = d["ticks"]
    step = np.diff(ticks[:, TICK])[same]
    ages = np.stack([ticks[:, STATE_READ] - ticks[:, c] for c in (OVERHEAD, WRIST)], 1) * 1000
    sequence = np.diff(ticks[:, [OVERHEAD_SEQ, WRIST_SEQ]], axis=0)[same]
    features = {k: (v["dtype"], v["shape"], v.get("names")) for k, v in info["features"].items()}
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    text = sorted({*map(str, tasks.index), *map(str, tasks.to_numpy().ravel())})
    return {
        "episodes": len(np.unique(episode)),
        "frames": n,
        "minutes": n / FPS / 60,
        "rows_equal_video": all(v == n for v in frames.values()),
        "index_continuous": bool(
            np.array_equal(d["index"], np.arange(n))
            and np.array_equal(np.bincount(episode), lengths["length"])
            and np.allclose(d["timestamp"], d["frame_index"] / FPS, atol=1e-3)
        ),
        "not_finite": int(sum((~np.isfinite(d[k])).sum() for k in ("q", "a", "sent", "ticks"))),
        "rate_hz": 1 / step.mean(),
        "jitter_ms": step.std() * 1000,
        "max_gap_s": step.max(),
        "image_age_ms": np.median(ages),
        "image_age_max_ms": ages.max(),
        "old_images": (ages > 150).mean(),
        "repeated_images": (sequence == 0).mean(),
        "skipped_images": np.maximum(sequence - 1, 0).sum() / sequence.size,
        "max_joint_step": np.abs(np.diff(d["q"], axis=0))[same].max(),
        "clamped": (np.abs(d["sent"] - d["a"]).max(1) > 0.01).mean(),
        "format": json.dumps([info["fps"], features, sorted(set(formats)), text], sort_keys=True),
    }


def episodes_of(tag: str, d: dict[str, np.ndarray], cache: Path) -> list[Episode]:
    """Episodes of the used version of a session. Shorter than one second there is nothing."""
    out = []
    for e in np.unique(d["episode_index"]):
        k = d["episode_index"] == e
        with np.load(cache / "frames" / f"{tag}_{e:03d}_overhead.npz") as z:
            video = {name: z[name] for name in z.files}
        out.append(
            Episode(tag[:4], int(e), d["q"][k], d["a"][k], d["sent"][k], d["ticks"][k], video)
        )
    return out


# ---------------------------------------------------------------- step 4: statistics

DRAWS = 2000


def _counts(sessions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How often each session is drawn in every bootstrap round, and the session of every row."""
    names, code = np.unique(sessions, return_inverse=True)
    draws = np.random.default_rng(0).integers(0, len(names), (DRAWS, len(names)))
    counts = np.stack([np.bincount(d, minlength=len(names)) for d in draws])
    return counts, code


def spread(table: pd.DataFrame, column: str) -> dict | None:
    """Number, median, quartiles and the 95 % interval of the median (bootstrap over sessions)."""
    table = table[table[column].notna()]
    if table.empty:
        return None
    order = np.argsort(table[column].to_numpy(float), kind="stable")
    value = table[column].to_numpy(float)[order]
    counts, code = _counts(table["session"].to_numpy(str))
    weight = np.cumsum(counts[:, code[order]], axis=1)
    middle = value[np.argmax(weight >= weight[:, -1:] / 2, axis=1)][weight[:, -1] > 0]
    q1, median, q3 = np.quantile(value, [0.25, 0.5, 0.75])
    low, high = np.quantile(middle, [0.025, 0.975])
    out = {"n": len(value), "median": median, "q1": q1, "q3": q3, "ci_low": low, "ci_high": high}
    return out


def share(table: pd.DataFrame, hit: pd.Series | np.ndarray) -> dict:
    """Share of rows that are hit, with a 95 % interval (bootstrap over sessions)."""
    hit = np.asarray(hit, float)
    if not len(hit):
        return {"n": 0, "hits": 0, "share": None, "ci_low": None, "ci_high": None}
    counts, code = _counts(table["session"].to_numpy(str))
    hits, total = (np.bincount(code, w, counts.shape[1]) for w in (hit, np.ones(len(hit))))
    drawn = (counts @ hits) / np.maximum(counts @ total, 1)
    low, high = np.quantile(drawn, [0.025, 0.975])
    return {
        "n": len(hit),
        "hits": int(hit.sum()),
        "share": hit.mean(),
        "ci_low": low,
        "ci_high": high,
    }


def control(episodes: list[Episode]) -> list[dict]:
    """How well the follower follows the leader: error and delay per joint and session."""
    rows = []
    for session in sorted({ep.session for ep in episodes}):
        own = [ep for ep in episodes if ep.session == session]
        for joint, name in enumerate(JOINTS):
            errors, lags = [], []
            speeds: list[tuple[np.ndarray, np.ndarray]] = []
            for ep in own:
                free = ep.keep.copy()
                if name == "gripper":  # while a cube is held the leader closes further on purpose
                    for i, j in cq.grasps(ep.q, ep.a):
                        free[max(0, i - 10) : j + 5] = False
                errors.append(np.abs(ep.a[:, joint] - ep.q[:, joint])[free])
                pair = (np.gradient(lowpass(x[:, joint : joint + 1])[:, 0]) for x in (ep.a, ep.q))
                speeds.append(tuple(np.where(free, v, 0) for v in pair))
            for lag in range(13):
                leader = np.concatenate([v[: len(v) - lag] for v, _ in speeds])
                follower = np.concatenate([v[lag:] for _, v in speeds])
                lags.append(np.corrcoef(leader, follower)[0, 1])
            k = int(np.argmax(lags))
            if 0 < k < 12:  # vertex of the parabola through the three best values
                a, b, c = lags[k - 1 : k + 2]
                k += 0.5 * (a - c) / (a - 2 * b + c)
            error = np.concatenate(errors)
            rows.append(
                {
                    "session": session,
                    "joint": name,
                    "error": np.median(error),
                    "error_p95": np.quantile(error, 0.95),
                    "delay_ms": k / FPS * 1000,
                }
            )
    return rows


def joint_limits() -> np.ndarray:
    """Calibrated range of the follower in degrees, gripper 0-100."""
    motors = json.loads((ROOT / "config" / "calibration" / "follower.json").read_text())
    half = np.array([(motors[j]["range_max"] - motors[j]["range_min"]) / 2 for j in JOINTS])
    limits = np.stack([-half, half], 1) * 360 / 4095
    limits[5] = [0, 100]
    return limits


def similar(
    state: np.ndarray,
    session: np.ndarray,
    query: np.ndarray,
    k: int,
    pool: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` most similar rows from other sessions and their distances, nearest first."""
    pool = np.arange(len(state)) if pool is None else np.flatnonzero(pool)
    near, distance = np.zeros((len(query), k), int), np.zeros((len(query), k))
    for part in np.array_split(np.arange(len(query)), len(query) // 250 + 1):
        d = ((state[query[part]][:, None] - state[pool]) ** 2).sum(2)
        d[session[query[part]][:, None] == session[pool]] = np.inf
        best = np.argpartition(d, k, axis=1)[:, :k]
        row = np.arange(len(part))[:, None]
        best = best[row, np.argsort(d[row, best], axis=1)]
        near[part], distance[part] = pool[best], np.sqrt(d[row, best])
    return near, distance


def moments(episodes: list[Episode], phase: dict, holds: pd.DataFrame) -> dict[str, np.ndarray]:
    """Random moments of all sessions, every row one situation and the action in it.

    Situation: joints, place of the cube to grasp next (or the X while one is held) and height of
    the stack. Action: movement of the leader within the next second."""
    rows = []
    rng = np.random.default_rng(0)
    for ep in episodes:
        own = holds[(holds.session == ep.session) & (holds.episode == ep.number)]
        grip = lowpass(ep.a)
        target = np.full((ep.n, 3), np.nan)
        last = 0
        for r in own.itertuples():
            i = int(r.i)
            target[last:i] = [r.right, r.front, r.level]
            target[i : int(r.j)] = [0, 0, r.level + 3]
            last = int(r.j)
        ok = np.where(ep.keep & np.isfinite(target[:, 0]) & (np.arange(ep.n) < ep.n - 30))[0]
        for f in rng.choice(ok, min(len(ok), 4 + len(ok) // 12), replace=False):
            step = grip[f + np.arange(3, 31, 3)] - ep.q[f]
            label = phase[ep.session, ep.number][f]
            rows.append((ep.session, label, *ep.q[f], *target[f], *step.ravel()))
    table = pd.DataFrame(rows)
    joints, target = table.iloc[:, 2:8].to_numpy(float), table.iloc[:, 8:11].to_numpy(float)
    action = table.iloc[:, 11:].to_numpy(float).reshape(-1, 10, 6)
    joints = joints / joints.std(0)
    return {
        "session": table[0].to_numpy(str),
        "phase": table[1].to_numpy(int),
        "joints": joints,
        # 5 cm in the place of the cube count as much as one standard deviation of a joint
        "joints_and_cube": np.c_[joints, target[:, :2] / 5, target[:, 2] * 10],
        "action": (action / action.std((0, 1))).reshape(len(table), -1),
    }


def neighbours(m: dict[str, np.ndarray]) -> dict:
    """Does the same situation lead to the same action? Compared are the ten most similar
    situations in other sessions."""
    session, label, action = m["session"], m["phase"], m["action"]
    rng = np.random.default_rng(0)
    out = {"situations": len(action)}
    query = np.sort(rng.choice(len(action), min(6000, len(action)), replace=False))
    total = ((action - action.mean(0)) ** 2).mean()
    k = 32
    for name in ("joints", "joints_and_cube"):
        near, distance = similar(m[name], session, query, k)
        error = ((action[query] - action[near[:, :10]].mean(1)) ** 2).mean(1)
        out[name] = {
            "explained": 1 - error.mean() / total,
            "explained_by_phase": {
                PHASES[p]: 1 - error[label[query] == p].mean() / total
                for p in np.unique(label[query])
            },
            "unusual_share": (distance[:, 9] > 1.0).mean(),
        }
    # two groups of actions in the same situation: bimodality coefficient on the main direction
    split = np.zeros(len(query), bool)
    chance = np.zeros(len(query), bool)
    for n, best in enumerate(near):
        x = action[best] - action[best].mean(0)
        main = np.linalg.svd(x, full_matrices=False)[2][0]
        split[n] = bimodality(x @ main) > 5 / 9
        chance[n] = bimodality(rng.normal(size=k)) > 5 / 9
    out["bimodal_share"], out["bimodal_by_chance"] = split.mean(), chance.mean()
    out["bimodal_by_phase"] = {
        PHASES[p]: split[label[query] == p].mean() for p in np.unique(label[query])
    }
    # how far does the leader move within the next second, 25 Dec against later sessions?
    early = np.isin(session, FIRST_DAY)
    length = np.linalg.norm(action.reshape(-1, 10, 6)[:, -1], axis=1)
    ratio = []
    for best in near:
        first = early[best]
        if 5 <= first.sum() <= k - 5:
            ratio.append(length[best][first].mean() / length[best][~first].mean())
    out["movement_25dec_to_later"] = {"n": len(ratio), "median": float(np.median(ratio))}
    return out


def first_day_effect(m: dict[str, np.ndarray], grasps: pd.DataFrame) -> dict:
    """Do the sessions of 25 Dec help to do what the later sessions do?

    The mean of the ten most similar cases predicts the movement within the next second, and the
    rotation of the jaws at a grasp. It may choose from other later sessions, from these and
    25 Dec, from 25 Dec alone, or from as many later cases as 25 Dec has."""
    rng = np.random.default_rng(0)

    def choices(session: np.ndarray) -> dict[str, np.ndarray]:
        first = np.isin(session, FIRST_DAY)
        few = np.zeros(len(first), bool)
        few[rng.choice(np.flatnonzero(~first), first.sum(), replace=False)] = True
        both = np.ones(len(first), bool)
        return {"later": ~first, "later and 25 Dec": both, "25 Dec": first, "fewer later": few}

    out: dict[str, dict] = {"movement": {}, "angle": {}}
    session, action = m["session"], m["action"]
    later = np.flatnonzero(~np.isin(session, FIRST_DAY))
    query = rng.choice(later, min(4000, len(later)), replace=False)
    total = ((action[query] - action[query].mean(0)) ** 2).mean(1)
    counts, code = _counts(session[query])
    drawn = {}
    for name, pool in choices(session).items():
        near, _ = similar(m["joints_and_cube"], session, query, 10, pool)
        error = ((action[query] - action[near].mean(1)) ** 2).mean(1)
        wrong, all_of_it = (np.bincount(code, w, counts.shape[1]) for w in (error, total))
        drawn[name] = 1 - (counts @ wrong) / (counts @ all_of_it)
        low, high = np.quantile(drawn[name], [0.025, 0.975])
        explained = 1 - error.sum() / total.sum()
        out["movement"][name] = {"explained": explained, "ci_low": low, "ci_high": high}
    gain = drawn["later and 25 Dec"] - drawn["later"]
    low, high = np.quantile(gain, [0.025, 0.975])
    found = [out["movement"][k]["explained"] for k in ("later and 25 Dec", "later")]
    out["movement"]["gain"] = {"explained": found[0] - found[1], "ci_low": low, "ci_high": high}

    g = grasps[grasps["carried"] & grasps["angle"].notna()]
    session = g["session"].to_numpy(str)
    # four times the angle: a cube looks the same after 90 degrees
    turn, jaws = (4 * np.deg2rad(g[c].to_numpy(float)) for c in ("turn", "axis"))
    state = np.c_[g[["right", "front"]].to_numpy(float) / 5, np.cos(turn), np.sin(turn)]
    later = np.flatnonzero(~np.isin(session, FIRST_DAY))
    for name, pool in choices(session).items():
        near, _ = similar(state, session, later, 10, pool)
        guess = np.arctan2(np.sin(jaws)[near].mean(1), np.cos(jaws)[near].mean(1))
        away = np.abs(off_square(np.rad2deg(guess - turn[later]) / 4))
        case = g.iloc[later].assign(away=away)
        out["angle"][name] = spread(case, "away") | {"oblique": (away > OBLIQUE).mean()}
    return out


def bimodality(x: np.ndarray) -> float:
    """Bimodality coefficient; above 5/9 there may be two groups (Pfister et al. 2013)."""
    n, z = len(x), (x - x.mean()) / x.std()
    skew = (z**3).mean() * np.sqrt(n * (n - 1)) / (n - 2)
    kurtosis = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * ((z**4).mean() - 3) + 6)
    return float((skew**2 + 1) / (kurtosis + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


# ---------------------------------------------------------------- start positions

CELL = 2.5  # cm
THIN = 5  # fewer grasps in a cell are thin


def outer_hull(points: np.ndarray, margin: float) -> np.ndarray:
    import cv2

    ring = margin * np.stack([np.cos(t := np.linspace(0, 2 * np.pi, 24)), np.sin(t)], 1)
    wide = (points[:, None] + ring).reshape(-1, 2).astype(np.float32)
    return cv2.convexHull(wide)[:, 0]


def grid(starts: pd.DataFrame) -> dict:
    """Grasps per cell of 2.5 cm inside the area that the arm reaches (cells centred on the X)."""
    import cv2

    points = starts[["right", "front"]].to_numpy(float)
    hull = outer_hull(points, CELL)
    radius = np.linalg.norm(points - BASE, axis=1)
    span = np.arange(-14, 15) * CELL
    x, y = np.meshgrid(span, span)
    inside = np.zeros(x.shape, bool)
    for i, j in np.ndindex(x.shape):
        place = np.array([x[i, j], y[i, j]])
        r = np.linalg.norm(place - BASE)
        inside[i, j] = (
            cv2.pointPolygonTest(hull[:, None], tuple(map(float, place)), False) >= 0
            and 12 <= r <= np.quantile(radius, 0.995)
            and to_rim(place) > 0
        )
    return {"x": span, "inside": inside, "count": grid_counts(starts)}


def grid_counts(starts: pd.DataFrame) -> np.ndarray:
    """Grasps per cell for all cubes together and for every colour."""
    points, cube = starts[["right", "front"]].to_numpy(float), starts["cube"].to_numpy()
    edges = np.arange(-14.5, 15) * CELL
    some = [points, *(points[cube == c] for c in range(3))]
    count = [np.histogram2d(p[:, 1], p[:, 0], bins=[edges, edges])[0] for p in some]
    return np.array(count).astype(int)


def coverage(cells: dict) -> dict:
    out = {}
    right = cells["x"][None] > 0
    for name, count in zip(("all", *COLOURS), cells["count"], strict=True):
        for side, where in (("", cells["inside"]), ("_right", cells["inside"] & right)):
            n = count[where]
            out[f"{name}{side}"] = {
                "cells": len(n),
                "empty": int((n == 0).sum()),
                "thin": int(((n > 0) & (n < THIN)).sum()),
                "ok": int((n >= THIN).sum()),
            }
    return out


def colour_from_place(starts: pd.DataFrame, k: int = 15) -> dict:
    """Accuracy of guessing the colour of a cube from its place alone. The answer comes from the
    ``k`` nearest starts in the other sessions, so 0.33 means that the place says nothing."""
    place = starts[["right", "front"]].to_numpy(float)
    session, cube = starts["session"].to_numpy(str), starts["cube"].to_numpy(int)
    near, _ = similar(place, session, np.arange(len(place)), k)
    votes = np.stack([(cube[near] == c).sum(1) for c in range(3)], 1)
    hit = votes.argmax(1) == cube
    out = share(starts, hit)
    out["by_session"] = {s: hit[session == s].mean() for s in np.unique(session)}
    return out


def orders(layouts: pd.DataFrame) -> dict:
    """Order of the colours from left to right and from the X outwards, as shares."""
    out = {}
    x = layouts[["r_right", "y_right", "g_right"]].to_numpy(float)
    y = layouts[["r_front", "y_front", "g_front"]].to_numpy(float)
    known = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    for name, value in (("left_to_right", x), ("near_to_far", np.hypot(x, y))):
        order = np.argsort(value[known], axis=1)
        names = ["".join("RYG"[c] for c in row) for row in order]
        out[name] = pd.Series(names).value_counts(normalize=True).to_dict()
    out["n"] = int(known.sum())
    return out


ZONE = 5.0  # cm, cells for the quality of the grasps; the 2.5 cm cells hold too few of them
TOUCHING, CLOSE = 3.4, 5.0  # cm between the centres; an edge is 2.8 cm, a diagonal 4.0 cm


def situations(grasps: pd.DataFrame) -> dict[str, pd.Series]:
    """Start situations that matter for a policy. A cube can be in several of them."""
    g, floor = grasps, grasps["start_level"] == 0
    from_cross = np.hypot(g["right"], g["front"])
    return {
        "touching another cube": g["nearest"] < TOUCHING,
        "close to another cube": (g["nearest"] >= TOUCHING) & (g["nearest"] < CLOSE),
        "on top of another cube": ~floor & ~g["taken"],
        "taken off a wrong tower": g["taken"] & (g["stood"] > 1) & ~g["open_start"],
        "within 5 cm of the X": floor & (from_cross < 5),
        "between X and robot": floor & (g["front"] < -5) & (g["right"].abs() < 5),
        "left of the X": floor & (g["right"] < 0),
        "less than 3 cm from the rim": g["rim"] < 3,
        "after a failed closing": (g["tries"] > 0) | g["shown_misgrip"],
    }


def grasp_quality(g: pd.DataFrame) -> dict:
    """The numbers that are compared between places, colours, days and situations."""
    tried = g[~g["open_start"] & ~g["shown_misgrip"] & g["carried"]]
    known = g[g["angle"].notna()]
    return {
        "n": len(g),
        "first_try": share(tried, (tried["tries"] == 0) & ~tried["again"]),
        "angle": spread(known, "angle"),
        "oblique": share(known, known["angle"] > OBLIQUE),
        "to_lift_s": spread(g, "to_lift_s"),
        "approach_efficiency": spread(g, "approach_efficiency"),
    }


def area_quality(starts: pd.DataFrame) -> dict:
    """Quality of the grasps per colour in four areas: right of the X by distance, and left."""
    distance = np.hypot(starts["right"], starts["front"])
    area = np.where(starts["right"] > 0, np.digitize(distance, [10, 20]), 3)
    names = ("right, up to 10 cm", "right, 10 to 20 cm", "right, more than 20 cm", "left")
    return {
        name: {
            colour: grasp_quality(starts[(area == k) & (starts["cube"] == c)])
            for c, colour in enumerate(COLOURS)
        }
        for k, name in enumerate(names)
    }


def zone_quality(starts: pd.DataFrame) -> pd.DataFrame:
    """Quality of the grasps per 5 cm cell, for all colours together and for each."""
    rows = []
    cell = np.round(starts[["right", "front"]].to_numpy(float) / ZONE).astype(int)
    for name, some in (
        ("all", starts),
        *((c, starts[starts.cube == k]) for k, c in enumerate(COLOURS)),
    ):
        own = cell[starts.index.get_indexer(some.index)]
        for (x, y), g in some.groupby([own[:, 0], own[:, 1]]):
            tried = g[g["carried"] & ~g["shown_misgrip"]]
            rows.append(
                {
                    "colour": name,
                    "right": x * ZONE,
                    "front": y * ZONE,
                    "n": len(g),
                    "first_try": ((tried["tries"] == 0) & ~tried["again"]).mean(),
                    "n_angle": g["angle"].notna().sum(),
                    "angle": g["angle"].median(),
                    "to_lift_s": g["to_lift_s"].median(),
                    "approach_efficiency": g["approach_efficiency"].median(),
                }
            )
    return pd.DataFrame(rows)


def landing(pushes: pd.DataFrame, cells: dict) -> dict:
    """Where the cubes lie after a push, and whether grasps from there were recorded."""
    out = {}
    knocks = pushes[(pushes["kind"] == "knock") & (pushes["left"] == 0)]
    x = cells["x"]
    for c, name in enumerate(COLOURS):
        t = knocks[["session", f"right_{c}", f"front_{c}"]].dropna()
        t = t.rename(columns={f"right_{c}": "right", f"front_{c}": "front"})
        column = np.round(t["right"] / CELL).astype(int) + len(x) // 2
        row = np.round(t["front"] / CELL).astype(int) + len(x) // 2
        inside = column.between(0, len(x) - 1) & row.between(0, len(x) - 1)
        column, row = column.clip(0, len(x) - 1), row.clip(0, len(x) - 1)
        starts = np.where(inside, cells["count"][0][row, column], 0)
        out[name] = {
            "right": spread(t, "right"),
            "front": spread(t, "front"),
            "right_of_x": share(t, t["right"] > 0),
            "in_ok_cells": share(t, starts >= THIN),
            "in_empty_cells": share(t, starts == 0),
            "near_rim": share(t, [to_rim(p) < 3 for p in t[["right", "front"]].to_numpy()]),
        }
    place = np.stack([knocks[[f"right_{c}", f"front_{c}"]].to_numpy(float) for c in range(3)], 1)
    gaps = np.stack([np.linalg.norm(place[:, c] - place[:, c - 1], axis=1) for c in range(3)], 1)
    known = np.isfinite(gaps).all(1)
    gaps = gaps[known].min(1)
    out["touching"] = share(knocks[known], gaps < TOUCHING)
    out["closer_than_5_cm"] = share(knocks[known], gaps < CLOSE)
    return out


def tested_layouts(starts: pd.DataFrame, radius: float = 3.0) -> list[dict]:
    """How many recorded grasps start near the places of the cubes in the policy tests?"""
    layouts = json.loads((ROOT / "results" / "test_layouts.json").read_text())
    place = starts[["right", "front"]].to_numpy(float)
    first = starts["session"].isin(FIRST_DAY).to_numpy()
    rows = []
    for number, cubes in layouts.items():
        for c, name in enumerate(COLOURS):
            at = to_table(2 * np.array(cubes[name]), 0.65 * EDGE)  # stored for 320x240 px
            near = np.linalg.norm(place - at, axis=1) < radius
            same = near & (starts["cube"].to_numpy() == c)
            row = {"layout": int(number), "cube": name, "right": at[0], "front": at[1]}
            row |= {
                "rim": to_rim(at),
                "starts_25dec": (near & first).sum(),
                "starts_all": near.sum(),
            }
            row |= {"same_colour_25dec": (same & first).sum(), "same_colour_all": same.sum()}
            rows.append(row)
    return rows


def folded(q: np.ndarray) -> np.ndarray:
    """The rest pose: upper arm all the way back, elbow bent. All policy tests started in it."""
    return (q[..., 1] < -95) & (q[..., 2] > 90)


def test_poses() -> pd.DataFrame:
    """Start pose of the arm in the policy tests of 28 Dec."""
    tests = [json.loads(f.read_text()) for f in sorted((ROOT / "results").glob("test_*/test.json"))]
    return pd.DataFrame(
        [t["pose"] for t in tests], columns=JOINTS, index=[t["time"] for t in tests]
    )


def start_poses(episodes: list[Episode]) -> dict:
    """Pose of the arm at the start of every episode, and how close the recordings come to the start
    poses of the policy tests."""
    first = np.array([ep.q[0] for ep in episodes])
    q = np.concatenate([ep.q for ep in episodes])
    session = np.concatenate([np.full(ep.n, ep.session) for ep in episodes])
    first_day = np.isin(session, FIRST_DAY)
    levels = {"min": 0, "p5": 0.05, "q1": 0.25, "median": 0.5, "q3": 0.75, "p95": 0.95, "max": 1}

    def describe(values: np.ndarray) -> dict:
        found = np.quantile(values, list(levels.values()), axis=0)
        return {j: dict(zip(levels, found[:, k], strict=True)) for k, j in enumerate(JOINTS)}

    out = {"episodes": len(first), "start_folded": int(folded(first).sum())}
    out["all_starts"] = describe(first)
    out["folded_frames"] = {}
    for name, some in (("25 Dec", first_day), ("later", ~first_day)):
        rest = q[some & folded(q)]
        out["folded_frames"][name] = {"frames": len(rest), "share": len(rest) / some.sum()}
        out["folded_frames"][name] |= describe(rest)
    tests = test_poses()
    out["tests"] = {"runs": len(tests)} | describe(tests.to_numpy(float))
    closest = []
    for pose in tests.to_numpy(float):
        apart = np.abs(q[:, :5] - pose[:5]).max(1)  # the joint that is furthest away, no gripper
        closest.append([apart.min(), apart[first_day].min(), (apart < 5).sum()])
    names = ("closest_deg", "closest_25dec_deg", "frames_within_5deg")
    for name, values in zip(names, np.transpose(closest), strict=True):
        out["tests"][name] = [values.min(), np.median(values), values.max()]
    return out


def workspace(episodes: list[Episode]) -> dict:
    """Range of the joints and of the gripper, and how much of it only one session visits."""
    q = np.concatenate([ep.q for ep in episodes])
    x = np.concatenate([ep.x for ep in episodes])
    session = np.concatenate([np.full(ep.n, int(ep.session[1:])) for ep in episodes])
    out = {"joints": {}}
    for k, (name, limit) in enumerate(zip(JOINTS, joint_limits(), strict=True)):
        low, high = np.quantile(q[:, k], [0.005, 0.995])
        near = (q[:, k] < limit[0] + 5) | (q[:, k] > limit[1] - 5)
        out["joints"][name] = {
            "low": low,
            "high": high,
            "limit_low": limit[0],
            "limit_high": limit[1],
        }
        out["joints"][name]["within_5_of_limit"] = near.mean()
    cube = np.floor(x / 5).astype(int)  # 5 cm
    places, index = np.unique(cube, axis=0, return_inverse=True)
    index = index.ravel()
    pairs = np.unique(np.c_[index, session], axis=0)
    sessions = np.bincount(pairs[:, 0], minlength=len(places))
    out |= {
        "cells_5cm": len(places),
        "frames_in_cells_of_one_session": (sessions[index] == 1).mean(),
    }
    return out


# ---------------------------------------------------------------- light and camera

# Parts of the image that never move, to see whether the camera did (640x480 px)
MARKS = {
    "x_mark": (slice(228, 278), slice(290, 342)),
    "front_rim": (slice(395, 478), slice(150, 520)),
    "robot_base": (slice(20, 110), slice(225, 400)),
}


def outline_of(img: np.ndarray) -> np.ndarray:
    """Edges of an image, so that brightness does not matter."""
    import cv2

    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))


def moved(img: np.ndarray, reference: np.ndarray, area: tuple[slice, slice]) -> tuple[float, float]:
    """Shift (px) of a part of the image against the reference, and how well it matches."""
    import cv2

    rows, columns = area
    top, left = max(0, rows.start - 10), max(0, columns.start - 10)
    around = img[top : min(480, rows.stop + 10), left : min(640, columns.stop + 10)]
    match = cv2.matchTemplate(around, reference[rows, columns], cv2.TM_CCOEFF_NORMED)
    _, best, _, (px, py) = cv2.minMaxLoc(match)

    def between(line: np.ndarray, k: int) -> float:
        if not 0 < k < len(line) - 1:
            return 0.0
        a, b, c = line[k - 1 : k + 2]
        return 0.5 * (a - c) / (a - 2 * b + c)

    dx = px + between(match[py], px) - (columns.start - left)
    dy = py + between(match[:, px], py) - (rows.start - top)
    return float(np.hypot(dx, dy)), float(best)


def camera_rows(tables: dict[str, list[np.ndarray]]) -> dict[str, dict]:
    """Shift of the marks and evenness of the light per session, from pictures of the free table."""
    import cv2

    middle = np.median([np.median(v, axis=0) for v in tables.values()], axis=0).astype(np.uint8)
    reference = outline_of(middle)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [np.array(TABLE)], 255)
    mask = cv2.erode(mask, np.ones((25, 25), np.uint8))[::4, ::4] > 0
    y, x = np.indices(mask.shape)
    columns = np.searchsorted(np.quantile(x[mask], [0.25, 0.5, 0.75]), x)
    part = 2 * columns + (y > np.median(y[mask]))
    out = {}
    for session, pictures in tables.items():
        row: dict[str, float] = {}
        for name, area in MARKS.items():
            found = [moved(outline_of(p), reference, area) for p in pictures]
            good = [shift for shift, match in found if match > 0.6]
            row[f"{name}_shift_px"] = float(np.median(good)) if good else np.nan
        picture = np.median(pictures, axis=0)[::4, ::4].astype(np.uint8)
        # medians of 4 x 2 parts of the table, so that cubes and the arm do not matter
        parts = np.array([np.median(picture[mask & (part == k)], axis=0) for k in range(8)])
        grey = parts.mean(1)
        row["brightness_range"] = np.ptp(grey) / np.median(grey)
        row["red_blue_range"] = np.ptp(parts[:, 2] / np.maximum(parts[:, 0], 1.0))
        out[session] = row
    return out


def light_row(tag: str, cache: Path) -> dict:
    """Light of a session: medians over one image per second of both cameras."""
    out = {}
    for camera in cq.CAMERAS:
        files = sorted((cache / "frames").glob(f"{tag}_*_{camera}.npz"))
        light = np.concatenate([np.load(f)["light"] for f in files])
        prefix = "" if camera == "overhead" else "wrist_"
        out[f"{prefix}brightness"] = np.median(light[:, :3].mean(1))
        out[f"{prefix}red_blue"] = np.median(light[:, 0] / np.maximum(light[:, 2], 1))
        out[f"{prefix}overexposed"] = light[:, 3].mean()
        out[f"{prefix}black"] = np.median(light[:, 4])
        out[f"{prefix}sharpness"] = np.median(light[:, 6])
        if camera == "overhead":
            out["shadow"] = np.quantile(light[:, 5], 0.1)  # with the arm out of the way
    return out


PALE = 0.3  # saturation of the top of a cube, 0 = grey


def cube_colours(grasps: pd.DataFrame) -> dict:
    """Do the raw colours of the three cubes stay apart? Every cube is given the colour whose mean
    in the first sessions (25 Dec, one kind of light) is closest."""
    g = grasps[grasps["b"].notna() & (grasps["clear"] > CLEAR)]
    b, green, r = (g[c].to_numpy(float) + 1 for c in ("b", "g", "r"))
    ratio = np.stack([np.log(r / green), np.log(b / green)], 1)
    cube = g["cube"].to_numpy(int)
    first = g["session"].isin(FIRST_DAY).to_numpy()
    means = np.array([np.median(ratio[first & (cube == c)], axis=0) for c in range(3)])
    away = np.linalg.norm(ratio[:, None] - means[None], axis=2)
    out = {"right": share(g, away.argmin(1) == cube), "by_light": {}}
    group = g["session"].map(light_group)
    for name in LIGHT_GROUPS:
        some = (group == name).to_numpy()
        out["by_light"][name] = share(g[some], (away.argmin(1) == cube)[some]) | {
            colour: [float(np.median(v[some & (cube == c)])) for v in (r, green, b)]
            for c, colour in enumerate(COLOURS)
        }
    # a lamp that is reflected by the top makes it pale
    g = grasps[grasps["b"].notna()]
    face = g[["b", "g", "r"]].to_numpy(float)
    pale = pd.Series(1 - face.min(1) / face.max(1) < PALE, g.index)
    out["pale"] = {name: {} for name in LIGHT_GROUPS}
    for (name, c), hit in pale.groupby([g["session"].map(light_group), g["cube"]]):
        out["pale"][name][COLOURS[int(c)]] = [int(hit.sum()), len(hit)]
    return out


def visibility(grasps: pd.DataFrame) -> dict:
    """Is the cube to be grasped in the image shortly before the jaws close?"""
    g = grasps[grasps["carried"] & ~grasps["open_start"]]
    out = {"overhead_last_second": spread(g, "overhead_visible")}
    seen = g[g["overhead_visible"].notna()]
    out["overhead_never"] = share(seen, seen["overhead_visible"] == 0)
    for before in WRIST_TIMES:
        known = g[g[f"wrist_{before}"].notna()]
        # 1 % of the wrist image is a tenth of what a cube between the jaws covers
        out[f"wrist_{before / FPS:.1f}s_before"] = share(known, known[f"wrist_{before}"] > 0.01)
        out[f"wrist_{before / FPS:.1f}s_area"] = spread(known, f"wrist_{before}")
    return out


# ---------------------------------------------------------------- limits and verdicts

# Fixed on 29 Dec, before any number per session was known. Hard reasons are cut out, or the
# session is dropped if they touch more than 20 % of it. Soft reasons are only named; three of them
# drop a session unless it shows a rare situation. "Rare" is everything that few sessions show:
# colours shuffled by hand, failures on purpose, light other than the most common.
MAX_DAMAGE = 0.20  # share of the frames
MAX_IMAGE_AGE = 0.05  # share of images older than 150 ms
MAX_FROZEN_S = 0.5
MAX_CAMERA_SHIFT = 5.0  # px
MAX_HEIGHT, MAX_PLACE = 1.0, 1.5  # cm, released red cube against the median of all sessions
MAX_JOINT_STEP = 30.0  # degrees between two frames
MAX_OBLIQUE = 1 / 3
MAX_COLOUR_FROM_PLACE = 0.60
MAX_STANDSTILL = 0.25

# Fast movements that clean_session.broken_frames() takes for damaged images, checked by eye:
# session, episode, frame
NOT_DAMAGED = {("s007", 0, 10), ("s011", 3, 10), ("s011", 3, 13), ("s018", 0, 857)}


def judge(row: dict) -> dict:
    """Hard and soft reasons of a session, the verdict and the cuts it needs."""
    hard, soft = [], []
    whole = []  # hard reasons that cannot be cut out
    if row["hand_frames"]:
        hard.append(f"hand in {row['hand_frames']} frames")
    if row["cuts"]:
        hard.append("damaged images")
    if not row["rows_equal_video"] or not row["index_continuous"] or row["not_finite"]:
        whole.append("rows and videos do not match")
    if row["old_images"] > MAX_IMAGE_AGE or row["max_gap_s"] > cq.MAX_GAP_S:
        whole.append("images and joints not in step")
    if row["frozen_s"] > MAX_FROZEN_S:
        whole.append("frozen images")
    if not row["cameras_right"] or row["camera_shift_px"] > MAX_CAMERA_SHIFT:
        whole.append("camera moved or swapped")
    if not row["same_format"]:
        whole.append("other format")
    if row["place_off_cm"] > MAX_PLACE:
        whole.append("red cube at another place")
    if row["wrong_order"]:
        whole.append("wrong order")
    if row["outside_limits"] or row["max_joint_step"] > MAX_JOINT_STEP:
        whole.append("joints out of range")
    if row["time_ratio"] > cq.MAX_TIME:
        soft.append(f"slow ({row['time_ratio']:.2f}x)")
    if row["sparc"] < cq.MIN_SPARC:
        soft.append(f"jerky (SPARC {row['sparc']:.2f})")
    if row["oblique"] > MAX_OBLIQUE:
        soft.append(f"{row['oblique']:.0%} oblique grasps")
    if row["drops"] >= 2 and row["drops"] > cq.MAX_MISS * row["transports"]:
        soft.append(f"{row['drops']} cubes lost")
    if row["mi"] < cq.MIN_MI:
        soft.append(f"unusual actions (MI {row['mi']:.2f})")
    if row["colour_from_place"] > MAX_COLOUR_FROM_PLACE:
        soft.append(f"place gives colour away ({row['colour_from_place']:.0%})")
    low, high = cq.TABLE_RANGE
    if not low <= row["brightness"] <= high or row["overexposed"] > cq.MAX_CLIPPED:
        soft.append("light")
    if row["standstill"] > MAX_STANDSTILL:
        soft.append(f"{row['standstill']:.0%} standstill")
    counted = len(soft)
    # The release height was meant to show a changed calibration. Where it is off, the heights of
    # the grasps are not, so the cube was let fall: a habit, not a defect.
    if row["height_off_cm"] > MAX_HEIGHT and row["grasp_height_off_cm"] > MAX_HEIGHT:
        whole.append("calibration changed")
    elif row["height_off_cm"] > MAX_HEIGHT and row["release_height_red"] > 0:
        soft.append(f"red let go {row['release_height_red']:.1f} cm above the table")
    if row["transports"] < cq.MIN_TRANSPORTS:
        soft.append("few transports")
    rare = row["session"] in {*SHUFFLED, *ON_PURPOSE, *SIDE_LAMP, *DAYLIGHT}
    damage = row["cut_s"] / (60 * row["minutes"])
    if whole or damage > MAX_DAMAGE or (counted >= 3 and not rare):
        verdict = "do not use"
    else:
        verdict = "use with cuts" if hard else "use"
    return {
        "verdict": verdict,
        "hard_reasons": "; ".join(hard + whole),
        "soft_reasons": "; ".join(soft),
    }


def damaged_images(tag: str, cache: Path) -> list[tuple[int, int]]:
    """Episode and frame of every damaged image of either camera."""
    found = set()
    for path in sorted((cache / "frames").glob(f"{tag}_*.npz")):
        _, episode, _ = path.stem.split("_")
        with np.load(path) as z:
            frames = np.where(z["damaged"])[0]
        found |= {(int(episode), int(f)) for f in frames}
    return sorted(f for f in found if (tag[:4], *f) not in NOT_DAMAGED)


def frozen(episodes: list[Episode], tag: str, cache: Path) -> float:
    """Longest time (s) in which an image did not change although the gripper moved."""
    longest = 0
    for ep in episodes:
        for camera in cq.CAMERAS:
            with np.load(cache / "frames" / f"{tag}_{ep.number:03d}_{camera}.npz") as z:
                same = (z["change"][: ep.n] < 0.15) & (ep.speed > 5)
            longest = max([longest, *(b - a for a, b in runs(same))])
    return longest / FPS


def skin_over_base(tag: str, cache: Path) -> int:
    """Stretches with new skin-coloured areas over the robot base, where a hand could go unnoticed.
    The housing and the cables are skin-coloured too, so this only says where to look."""
    maps = []
    for path in sorted((cache / "frames").glob(f"{tag}_*_overhead.npz")):
        with np.load(path) as z:
            maps.append(np.unpackbits(z["skin"][::2], axis=1)[:, : 34 * 66])
    seen = np.concatenate(maps).astype(bool)
    return len(runs((seen & (seen.mean(0) < 0.1)).sum(1) > 25))


# ---------------------------------------------------------------- everything together


@dataclass(eq=False)
class Data:
    """All tables of the used versions."""

    roots: dict[str, Path]  # used version: tag -> folder
    originals: dict[str, Path]
    technical: dict[str, dict]  # by tag, also of the originals that have a copy
    episodes: list[Episode]
    events: dict[tuple, list[dict]]
    phase: dict[tuple, np.ndarray]
    grasps: pd.DataFrame
    pushes: pd.DataFrame
    layouts: pd.DataFrame
    rounds: pd.DataFrame
    corrections: pd.DataFrame
    camera: dict[str, dict]
    rated: dict[str, dict]  # numbers of check_quality.py
    prepared: dict[str, dict]
    segments: pd.DataFrame

    @property
    def starts(self) -> pd.DataFrame:
        """Grasps from the table: the place of a cube right before it is grasped."""
        g = self.grasps
        some = (g["start_level"] == 0) & ~g["open_start"] & ~g["taken"]
        return g[some & (g["carried"] | g["slipped"])].reset_index(drop=True)


def measure(cache: Path) -> Data:
    """Steps 1 to 3 and the tables."""
    from collect import training_copy

    originals = {s: r for s, r in find_sessions(TASK).items() if s not in NEVER_USED}
    chosen = {s: training_copy(TASK, r) for s, r in originals.items()}  # as collect.py merge
    roots = {s if chosen[s] == originals[s] else f"{s}c": r for s, r in chosen.items()}
    print("1/4 every video frame", file=sys.stderr, flush=True)
    scan_all(roots, cache)

    print("2/4 joints and events", file=sys.stderr, flush=True)
    side = mp.get_context("spawn").Pool(1)
    rated = side.apply_async(rate_all, (roots,))
    d = {tag: load(root) for tag, root in roots.items()}
    checks = {tag: technical(roots[tag], d[tag]) for tag in roots}
    segments = []
    for session, root in originals.items():
        whole = d[session] if session in d else load(root)
        if session not in checks:
            checks[session] = technical(root, whole)
        segments += [{"session": session, **row} for row in segment_starts(root, whole)]
    episodes, events, phase, jobs = [], {}, {}, []
    (cache / "look").mkdir(parents=True, exist_ok=True)
    for tag, root in roots.items():
        videos = {c: [j for j in video_jobs(root) if j[0] == c] for c in cq.CAMERAS}
        for ep in episodes_of(tag, d[tag], cache):
            key = (ep.session, ep.number)
            episodes.append(ep)
            events[key] = story(ep)
            phase[key] = phases(ep, events[key])
            wish = wishes(ep, events[key])
            job = {c: videos[c][ep.number] for c in cq.CAMERAS}
            stamps = [Path(j[1]).stat().st_mtime_ns for j in job.values()]
            name = json.dumps([CACHE_VERSION, stamps, wish])
            jobs.append((cache / "look" / f"{tag}_{ep.number:03d}.npz", name, job, wish))

    print("3/4 single frames", file=sys.stderr, flush=True)
    look_all(jobs)

    print("4/4 statistics", file=sys.stderr, flush=True)
    rows: dict[str, list] = {
        k: [] for k in ("grasps", "pushes", "layouts", "rounds", "corrections")
    }
    tables: dict[str, list] = {}
    for ep, (path, *_) in zip(episodes, jobs, strict=True):
        own = events[ep.session, ep.number]
        with np.load(path) as pictures:
            rows["grasps"] += grasp_rows(ep, own, pictures)
            if pictures["background"].size:
                tables.setdefault(ep.session, []).append(pictures["background"])
        rows["pushes"] += push_rows(ep, own)
        rows["layouts"] += layout_rows(ep, own)
        rows["rounds"] += round_rows(ep, own)
        rows["corrections"] += correction_rows(ep, own)
    prepared = {tag: preparation(tag, d[tag], phase) for tag in roots}
    with side:
        numbers = rated.get()
    return Data(
        roots=roots,
        originals=originals,
        technical=checks,
        episodes=episodes,
        events=events,
        phase=phase,
        camera=camera_rows(tables),
        rated=numbers,
        prepared=prepared,
        segments=pd.DataFrame(segments),
        **{k: pd.DataFrame(v) for k, v in rows.items()},
    )


def preparation(tag: str, d: dict, phase: dict) -> dict:
    """What every variant of prepare_dataset.py would do to a session."""
    sizes = chunk_sizes()
    moving = np.concatenate([phase[tag[:4], e] for e in np.unique(d["episode_index"])])
    out = {}
    for name, variant in VARIANTS.items():
        state = prepared(d, *variant)
        out[name] = {"frames": len(state), **chunk_effect(d, state, sizes)}
        out[name] |= {"trimmed": int((state == 1).sum()), "idle": int((state == 2).sum())}
        for k, reason in ((1, "trimmed"), (2, "idle")):
            count = np.bincount(moving[state == k], minlength=len(PHASES))
            out[name][f"{reason}_by_phase"] = dict(zip(PHASES, map(int, count), strict=True))
    return out


def rate_all(roots: dict[str, Path]) -> dict[str, dict]:
    """Time, smoothness and mutual information as check_quality.py measures them, but for the
    versions that are used."""
    joints = {tag[:4]: cq.analyse_joints(root) for tag, root in roots.items()}
    mi = cq.mutual_information({s: j["mi"] for s, j in joints.items()})
    return {s: cq.rate(j, mi[s], None)[0] for s, j in joints.items()}


def session_rows(data: Data, cache: Path) -> pd.DataFrame:
    """One row per session: results/dataset/sessions.csv."""
    formats = [v["format"] for v in data.technical.values()]
    usual = max(set(formats), key=formats.count)
    from_place = colour_from_place(data.starts)["by_session"]
    limits = joint_limits()
    rows = []
    for tag, root in data.roots.items():
        session = tag[:4]
        original, used = data.technical[session], data.technical[tag]
        episodes = [ep for ep in data.episodes if ep.session == session]
        tables = (data.grasps, data.pushes, data.corrections, data.starts)
        g, pushes, failures, starts = (t[t["session"] == session] for t in tables)
        g = g[g["carried"]]
        phase = np.concatenate([data.phase[session, ep.number] for ep in episodes])
        keep = np.concatenate([ep.keep for ep in episodes])
        q = np.concatenate([ep.q for ep in episodes])
        rated = data.rated[session]
        checked = TASK / "quality" / f"{session}.json"
        hands = (
            json.loads(checked.read_text())["result"].get("hands_s") if checked.exists() else None
        )
        cleaning = root / "cleaning.json"
        row = {
            "session": session,
            "date": f"{root_day(data.originals[session])}",
            "role": role_of(session),
            "light": LIGHT.get(session, "lamp (no note)"),
            "colours": "shuffled by hand" if session in SHUFFLED else "as they fell",
            "version": "cleaned copy" if tag != session else "original",
            "episodes": used["episodes"],
            "frames": used["frames"],
            "minutes": used["minutes"],
            "original_episodes": original["episodes"],
            "original_frames": original["frames"],
            "original_minutes": original["minutes"],
            "cut_minutes": original["minutes"] - used["minutes"],
            "hands_cut_s": hands if tag != session else 0.0,
            "cut_reason": cut_reason(json.loads(cleaning.read_text())) if cleaning.exists() else "",
        }
        names = (
            "rate_hz",
            "jitter_ms",
            "max_gap_s",
            "image_age_ms",
            "image_age_max_ms",
            "old_images",
        )
        names += ("repeated_images", "skipped_images", "rows_equal_video", "index_continuous")
        names += ("not_finite", "max_joint_step", "clamped")
        row |= {name: used[name] for name in names}
        row["same_format"] = used["format"] == usual and original["format"] == usual
        row["frozen_s"] = frozen(episodes, tag, cache)
        row["hand_frames"] = int(2 * sum(ep.video["hands"][: ep.n, 0].sum() for ep in episodes))
        # the hand on the leader arm, outside the table at the right edge of the image
        row["corner_hand_s"] = 2 * sum(ep.video["hands"][: ep.n, 1].sum() for ep in episodes) / FPS
        row["skin_over_base"] = skin_over_base(tag, cache)
        damaged = damaged_images(tag, cache)
        row["damaged_images"] = len(damaged)
        # 0.1 s around each damaged image, as clean_session.py --cut takes it
        cuts = [(e, int(f / FPS * 10) / 10) for e, f in damaged]
        row["cuts"] = " ".join(f"{e}:{s:.1f}-{s + 0.1:.1f}" for e, s in cuts)
        row["cut_s"] = 0.1 * len(cuts)
        row["outside_limits"] = int(((q < limits[:, 0] - 1) | (q > limits[:, 1] + 1)).any(1).sum())

        aimed = g[~g["aside"] & ~g["cut"]]
        tried = g[~g["open_start"] & ~g["shown_misgrip"]]
        towers = (aimed["on_stack"] & (aimed["level"] == 2)).sum()
        row |= {"transports": len(g), "towers": int(towers)}
        row["towers_per_min"] = towers / used["minutes"]
        row["pushes"] = int(((pushes["kind"] == "knock") & (pushes["left"] == 0)).sum())
        row["first_try"] = ((tried["tries"] == 0) & ~tried["again"]).mean()
        row["first_try_n"] = len(tried)
        missed = failures[failures["kind"] == "failed grasp"]
        shown = missed["on_purpose"].astype(bool)
        row["misgrips"] = int(missed["tries"].sum() - shown.sum())
        row["misgrips_on_purpose"] = int(shown.sum())
        row["drops"] = int(aimed["dropped"].sum())
        fallen = failures[failures["kind"] == "collapse"]["on_purpose"].astype(bool)
        row |= {"collapses": int((~fallen).sum()), "collapses_on_purpose": int(fallen.sum())}
        row["repairs"] = int((failures["kind"] == "wrong or crooked tower").sum())
        placed = aimed[aimed["on_stack"]]
        row["wrong_order"] = int((~placed["right_order"].astype(bool)).sum())

        row |= {"time_ratio": rated["time"], "sparc": rated["sparc"], "ldlj": rated["ldlj"]}
        row |= {"submovements": rated["sub"], "mi": rated["mi"]}
        for name in ("speed", "peak_speed", "efficiency", "approach_efficiency", "to_lift_s"):
            row[name] = g[name].median()
        row |= {"standstill": (~keep).mean(), "correction": (keep & (phase == CORRECTION)).mean()}
        angle = g["angle"].dropna()
        row |= {"angle": angle.median(), "angles_known": len(angle)}
        row["oblique"] = (angle > OBLIQUE).mean()
        red = placed[placed["level"] == 0]
        row["release_height_red"] = red["end_height"].median()
        row["grasp_height"] = g[(g["start_level"] == 0) & ~g["open_start"]]["height"].median()
        row |= {"red_right": red["put_right"].median(), "red_front": red["put_front"].median()}
        row |= {"starts": len(starts), "starts_right": (starts["right"] > 0).mean()}
        row["starts_rim"] = (starts["rim"] < 3).mean()
        row["colour_from_place"] = from_place.get(session, np.nan)
        camera = data.camera[session]
        row |= light_row(tag, cache) | {
            k: camera[k] for k in ("brightness_range", "red_blue_range")
        }
        row["camera_shift_px"] = np.nanmax([camera[f"{m}_shift_px"] for m in MARKS])
        for name, effect in data.prepared[tag].items():
            column = name.replace(",", "").replace(" ", "_")
            row[f"prepared_{column}_min"] = effect["kept"] / FPS / 60
        # the overhead image is mostly white table with the dark rim; the wrist camera sees the jaws
        row["cameras_right"] = row["black"] > 5 * row["wrist_black"]
        rows.append(row)
    out = pd.DataFrame(rows)
    for name, column in (
        ("height_off_cm", "release_height_red"),
        ("grasp_height_off_cm", "grasp_height"),
    ):
        out[name] = (out[column] - out[column].median()).abs()
    middle = out[["red_right", "red_front"]].median()
    out["place_off_cm"] = np.hypot(*(out[["red_right", "red_front"]] - middle).to_numpy(float).T)
    return pd.concat([out, pd.DataFrame([judge(r) for r in out.to_dict("records")])], axis=1)


def root_day(root: Path) -> str:
    """Recording day from the folder sessions/DDMMYYYY."""
    day = root.parent.name
    return f"{day[4:]}-{day[2:4]}-{day[:2]}"


def cut_reason(cleaning: dict) -> str:
    reasons = ["hands"]
    if cleaning.get("misgrips"):
        reasons.append("way into the misgrips")
    if cleaning.get("cut"):
        reasons.append("single places by hand")
    return ", ".join(reasons)


# ---------------------------------------------------------------- summary: metrics.json

GROUPS = ("25 Dec", "later, as they fell", "later, shuffled by hand")


def group_of(session: str) -> str:
    return GROUPS[0 if session in FIRST_DAY else 2 if session in SHUFFLED else 1]


def compare(table: pd.DataFrame, column: str) -> dict:
    """All sessions, the three groups, and how far 25 Dec is from the later sessions. The difference
    counts as proven if its 95 % interval does not contain zero."""
    group = table["session"].map(group_of)
    out = {"all": spread(table, column)}
    out |= {name: spread(table[group == name], column) for name in GROUPS}
    known = table[table[column].notna()]
    first = known["session"].isin(FIRST_DAY)
    drawn = [medians(known[some], column, seed) for seed, some in enumerate((first, ~first))]
    low, high = np.quantile(drawn[1] - drawn[0], [0.025, 0.975])
    middle = known[~first][column].median() - known[first][column].median()
    return out | {"later_minus_25dec": {"median": middle, "ci_low": low, "ci_high": high}}


def medians(table: pd.DataFrame, column: str, seed: int) -> np.ndarray:
    """Median of every bootstrap round, sessions drawn with replacement."""
    values = [v.to_numpy(float) for _, v in table.groupby("session")[column]]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), (DRAWS, len(values)))
    return np.array([np.median(np.concatenate([values[k] for k in d])) for d in draws])


def shares(table: pd.DataFrame, hit: pd.Series) -> dict:
    """share() for all sessions and the three groups."""
    group = table["session"].map(group_of)
    out = {"all": share(table, hit)}
    return out | {name: share(table[group == name], hit[group == name]) for name in GROUPS}


def success(data: Data) -> dict:
    """How often every step works. Failures shown on purpose are counted apart."""
    g, r = data.grasps, data.rounds
    aimed = g[g["carried"] & ~g["cut"] & ~g["aside"]]
    planned = (aimed["session"] == "s045") & aimed["fell"]  # towers made to fall for the camera
    out: dict[str, dict] = {"place": {}}
    for c, name in enumerate(COLOURS):
        some = aimed[(aimed["cube"] == c) & ~planned]
        out["place"][name] = share(some, some["on_stack"] & ~some["fell"])
    pushed = data.pushes[data.pushes["kind"] == "knock"]
    shown = pushed["session"] == "s045"  # there cubes were left standing on purpose
    out["knock_over"] = share(pushed[~shown], pushed[~shown]["left"] == 0)
    left = pushed[shown]["left"]
    out["knock_over_on_purpose"] = {"n": len(left), "cubes_left_standing": int((left > 0).sum())}
    out["lost_on_the_way"] = share(aimed, aimed["dropped"])
    placed = aimed[aimed["on_stack"] & ~planned]
    out["fell_off_the_stack"] = share(placed, placed["fell"])

    tried = g[g["carried"] & ~g["open_start"] & ~g["shown_misgrip"]]
    first = (tried["tries"] == 0) & ~tried["again"]
    out["first_try"] = shares(tried, first)
    out["first_try"] |= {
        c: share(tried[tried.cube == k], first[tried.cube == k]) for k, c in enumerate(COLOURS)
    }
    f = data.corrections
    missed = f[(f["kind"] == "failed grasp") & ~f["on_purpose"].astype(bool)]
    out["closings_per_grasp"] = (len(tried) + missed["tries"].sum()) / len(tried)

    whole = r[r["finished"].astype(bool) & r["whole"].astype(bool)]
    planned = whole["repairs"] > 0
    out["rounds"] = {
        "finished": int(r["finished"].sum()),
        "whole": len(whole),
        "with_failure_on_purpose": int(planned.sum()),
    }
    whole = whole[~planned]
    clean = (whole[["failed", "drops", "falls"]].sum(axis=1) == 0) & (whole["pushes"] == 1)
    out["rounds"] |= {
        "without_any_fault": share(whole, clean),
        "seconds": compare(whole[whole["seconds"].notna()], "seconds"),
        "seconds_without_fault": compare(whole[whole["seconds"].notna() & clean], "seconds"),
    }
    out["corrections"] = {}
    for (kind, on_purpose), t in f.groupby([f["kind"], f["on_purpose"].astype(bool)]):
        row = {
            "n": len(t),
            "sessions": t["session"].value_counts(sort=False).to_dict(),
            "solved": int(t["solved"].sum()),
            "solved_without_another_failure": int(t["clean"].sum()),
            "unsolved": t[~t["solved"].astype(bool)]["session"].value_counts(sort=False).to_dict(),
            "seconds": spread(t, "seconds"),
        }
        if kind == "failed grasp":
            row["failed_closings"] = int(t["tries"].sum())
            row["several_in_a_row"] = int((t["tries"] > 1).sum())
            row["most_in_a_row"] = int(t["tries"].max())
        if kind == "wrong or crooked tower":
            row["cubes_moved"] = int(t["tries"].sum())
        out["corrections"][f"{kind}, {'on purpose' if on_purpose else 'by accident'}"] = row
    return out


def time_shares(data: Data) -> dict:
    """Minutes per phase, colour and group."""
    rows = []
    for ep in data.episodes:
        phase = np.where(ep.keep, data.phase[ep.session, ep.number], STANDSTILL)
        rows.append([ep.session, *np.bincount(phase, minlength=len(PHASES))])
    t = pd.DataFrame(rows, columns=["session", *PHASES])
    group = t["session"].map(group_of)
    out = {"minutes": (t[list(PHASES)].sum() / FPS / 60).to_dict()}
    whole = np.bincount(np.concatenate(list(data.phase.values())), minlength=len(PHASES))
    out["minutes_by_movement"] = dict(zip(PHASES, whole / FPS / 60, strict=True))  # with standstill
    for name, some in (("all", group.notna()), *((g, group == g) for g in GROUPS)):
        total = t[some][list(PHASES)].sum()
        out[name] = (total / total.sum()).to_dict()
    g = data.grasps
    out["handling_minutes"] = {
        c: g[g.cube == k]["handling_s"].sum() / 60 for k, c in enumerate(COLOURS)
    }
    return out


MOTION = (
    "seconds",
    "sparc",
    "ldlj",
    "sub",
    "speed",
    "peak_speed",
    "peak_acceleration",
    "efficiency",
)
APPROACH_COLUMNS = (
    "transport_s",
    "approach_s",
    "approach_efficiency",
    "hesitation_s",
    "near_s",
    "grasp_s",
    "place_s",
)
HOLD = ("angle", "offset_jaws", "offset_side", "height", "tilt", "opening", "held", "squeeze")


def quality(data: Data) -> dict:
    """Movement, grasp and place, each for all sessions and the three groups."""
    g = data.grasps[data.grasps["carried"]]
    out = {name: compare(g, name) for name in (*MOTION, *APPROACH_COLUMNS, *HOLD)}
    known = g[g["angle"].notna()]
    out["straight"] = shares(known, known["angle"] < STRAIGHT)
    out["oblique"] = shares(known, known["angle"] > OBLIQUE)
    slow = g[g["hesitation_s"].notna()]
    out["hesitation_over_1s"] = shares(slow, slow["hesitation_s"] >= 1)
    put = g[g["on_stack"] & ~g["cut"]].copy()
    put["from_x"] = np.hypot(put["put_right"], put["put_front"])
    put["from_below"] = np.hypot(put["on_right"], put["on_front"])
    for k, name in enumerate(COLOURS):
        some = put[(put["level"] == k) & (put["cube"] == k)]
        out[f"{name}_from_x"] = compare(some, "from_x")
        out[f"{name}_release_height"] = compare(some, "end_height")
        if k:
            out[f"{name}_from_cube_below"] = compare(some, "from_below")
    out["tower_lean"] = compare(put, "lean")
    knocks = data.pushes[(data.pushes["kind"] == "knock")]
    for name in ("direction", "peak_speed", "height", "seconds"):
        out[f"push_{name}"] = compare(knocks, name)
    return out


def preparation_total(data: Data) -> dict:
    """Both ways to a training dataset, added up over all sessions."""
    out = {}
    shown = [e for e in data.episodes if starts_with_misgrip(e, holds_of(data, e))]
    lost = [e for e in shown if e.number]  # the first episode of a session keeps its start
    for name, (start, _, _) in VARIANTS.items():
        rows = [v[name] for v in data.prepared.values()]
        total = {
            k: sum(r[k] for r in rows)
            for k in ("frames", "kept", "trimmed", "idle", "gaps", "episodes")
        }
        row = {k: total[k] for k in ("frames", "kept", "gaps", "episodes")}
        row |= {f"{k}_minutes": total[k] / FPS / 60 for k in ("kept", "trimmed", "idle")}
        row["max_step"] = max(r["max_step"] for r in rows)
        for model in chunk_sizes():
            for what in ("over_gap", "incomplete"):
                row[f"{model}_{what}"] = sum(r[f"{model}_{what}"] for r in rows) / total["kept"]
        for reason in ("trimmed", "idle"):
            added = pd.DataFrame([r[f"{reason}_by_phase"] for r in rows]).sum() / FPS / 60
            row[f"{reason}_minutes_by_phase"] = added.to_dict()
        row["corrections_without_their_start"] = len(lost) if start else 0
        out[name] = row
    out["chunk_sizes"] = chunk_sizes()
    # how long do the jaws stay closed beside the cube, and what is left without the first second?
    closed = np.array([np.argmax(e.grip > e.grip[:12].mean() + 3) / FPS for e in shown])
    left = np.where([e.number > 0 for e in shown], np.maximum(closed - 1, 0), closed)
    out["shown_misgrips"] = {
        "n": len(shown),
        "closed_s": spread(pd.DataFrame({"session": [e.session for e in shown], "s": closed}), "s"),
        "closed_total_s": closed.sum(),
        "closed_total_after_trim_s": left.sum(),
        "nothing_left_after_trim": int((left < 0.1).sum()),
    }
    s = data.segments
    old = s["session"] <= "s016"  # from s017 on the recorder saves in its own process
    out["segment_starts"] = {
        name: {
            "segments": len(t),
            "pause_s": [t["pause"].min(), t["pause"].max()],
            "arm_catches_up": int((t["seconds"] > 0).sum()),
            "seconds": t["seconds"].sum(),
            "longest_s": t["seconds"].max(),
            "leader_ahead_deg": t["apart"].max(),
        }
        for name, t in (("until s016", s[old]), ("from s017", s[~old]))
    }
    return out


def holds_of(data: Data, ep: Episode) -> list[dict]:
    return [s for s in data.events[ep.session, ep.number] if s["kind"] == "hold"]


def session_ends(data: Data) -> dict:
    """What happens in the last 10 s of the sessions, which prepare_dataset.py cuts off?"""
    rows = []
    for session in sorted({ep.session for ep in data.episodes}):
        ep = [e for e in data.episodes if e.session == session][-1]
        start = ep.n - 10 * FPS
        f = data.corrections
        f = f[
            (f["session"] == session) & (f["episode"] == ep.number) & ~f["on_purpose"].astype(bool)
        ]
        rows.append(
            {
                "failure": bool((f["t"] * FPS >= start).any()),
                "still": (~ep.keep[int(max(0, start)) :]).mean(),
            }
        )
    t = pd.DataFrame(rows)
    return {
        "sessions": len(t),
        "with_failure": int(t["failure"].sum()),
        "standstill": t["still"].mean(),
    }


def transitions(data: Data) -> dict:
    """What follows the push of a complete tower, how the pieces of the recordings begin, and what
    the arm does after standing still in the rest pose. A policy learns all of it."""
    pushes, begins = [], []
    chunk, waits = chunk_sizes()["act"], dict.fromkeys(("leaves", "ends", "stays"), 0)
    for ep in data.episodes:
        events, rest = data.events[ep.session, ep.number], folded(ep.q)
        for k, s in enumerate(events):
            if s["kind"] == "knock" and not s["left"]:
                after = (h["i"] for h in events[k + 1 :] if h["kind"] in ("hold", "misgrip"))
                grasp = next(after, None)
                until = ep.n if grasp is None else grasp
                row = {"session": ep.session, "goes_on": grasp is not None}
                row["folds_back"] = bool(rest[s["until"] : until].any())
                row["seconds"] = np.nan if grasp is None else (grasp - s["until"]) / FPS
                pushes.append(row)
        first = next((s for s in events if s["kind"] in ("hold", "knock")), None)
        if first is not None:
            row = {"session": ep.session, "cubes": len(first["stack"]), "at_rest": rest[0]}
            begins.append(row | {"in_gripper": first.get("open_start", False)})
        for i in np.flatnonzero(rest & (ep.speed < 1)):
            ahead = rest[i : i + chunk]
            stays = "ends" if len(ahead) < chunk else "stays"
            waits[stays if ahead.all() else "leaves"] += 1
    p, b = pd.DataFrame(pushes), pd.DataFrame(begins)
    out: dict[str, dict] = {"after_push": {}, "begins": {}}
    for name, t in p.groupby(p["session"].map(group_of)):
        folds, direct = t["folds_back"], t[t["goes_on"] & ~t["folds_back"]]
        out["after_push"][name] = {
            "n": len(t),
            "next_grasp": len(direct),  # without folding back before
            "folds_back": int(folds.sum()),
            "folds_back_then_grasp": int((folds & t["goes_on"]).sum()),
            "piece_ends_before": int((~folds & ~t["goes_on"]).sum()),
            "seconds_to_grasp": spread(direct, "seconds"),
        }
    for cubes, t in b[~b["in_gripper"].astype(bool)].groupby("cubes"):
        out["begins"][f"{cubes} on the X"] = {"n": len(t), "at_rest": int(t["at_rest"].sum())}
    out["begins"]["cube in the gripper"] = {"n": int(b["in_gripper"].sum())}
    # standing still in the rest pose: does the arm leave it within the next chunk of ACT?
    out["still_at_rest_s"] = {k: v / FPS for k, v in waits.items()}
    return out


def passes(sessions: pd.DataFrame) -> dict:
    """How often does a training see every frame, with the steps in the training scripts?"""
    first = sessions["session"].isin(FIRST_DAY)
    frames = {"all": sessions["frames"].sum(), "25 Dec": sessions["frames"][first].sum()}
    out = {}
    for policy in ("act", "smolvla"):
        text = (ROOT / "scripts" / "training" / f"train_{policy}.sh").read_text()
        batch, steps = (int(re.search(rf"--{k}=(\d+)", text)[1]) for k in ("batch_size", "steps"))
        out[policy] = {"batch_size": batch, "steps": steps}
        out[policy]["passes"] = {name: batch * steps / n for name, n in frames.items()}
    return out


def inventory(data: Data, sessions: pd.DataFrame) -> dict:
    s = sessions
    out = {}
    for name, prefix in (("original", "original_"), ("used", "")):
        out[name] = {"sessions": len(s)} | {
            k: s[prefix + k].sum() for k in ("episodes", "frames", "minutes")
        }
    copies = s["version"] == "cleaned copy"
    out["cleaned_copies"] = int(copies.sum())
    out["cut_minutes"], out["hands_minutes"] = s["cut_minutes"].sum(), s["hands_cut_s"].sum() / 60
    for name, key in (
        ("by_day", s["date"]),
        ("by_group", s["session"].map(group_of)),
        ("by_light", s["session"].map(light_group)),
        ("by_role", s["role"]),
    ):
        out[name] = {
            k: {
                "sessions": len(t),
                "minutes": t["minutes"].sum(),
                "transports": t["transports"].sum(),
            }
            for k, t in s.groupby(key)
        }
    # light and colours together: how much shuffled data is there in every light?
    light = s["session"].map(light_group)
    out["shuffled_by_light"] = {
        k: t[t["session"].isin(SHUFFLED)]["minutes"].sum() for k, t in s.groupby(light)
    }
    out["never_used"] = never_used()
    out["verdicts"] = s["verdict"].value_counts().to_dict()
    return out


def never_used() -> dict:
    """The sessions that were sorted out before, as check_quality.py rates them."""
    found = find_sessions(TASK)
    out = {}
    for session in NEVER_USED:
        if session in found:
            row = cq.rate(cq.analyse_joints(found[session]), None, None)[0]
            out[session] = {"minutes": row["min"], "transports": row["n"]}
            out[session] |= {"time_ratio": row["time"], "sparc": row["sparc"]}
    return out


def technical_summary(data: Data, sessions: pd.DataFrame) -> dict:
    s = sessions
    names = ("rate_hz", "jitter_ms", "max_gap_s", "image_age_ms", "image_age_max_ms")
    names += ("repeated_images", "skipped_images", "max_joint_step", "clamped", "camera_shift_px")
    out = {k: {"min": s[k].min(), "median": s[k].median(), "max": s[k].max()} for k in names}
    weight = s["frames"] / s["frames"].sum()
    out["clamped"]["all_frames"] = (s["clamped"] * weight).sum()
    out["datasets_checked"] = len(data.technical)  # also the originals that have a copy
    out["different_formats"] = len({v["format"] for v in data.technical.values()})
    out["rows_equal_video"] = sum(v["rows_equal_video"] for v in data.technical.values())
    out["index_continuous"] = sum(v["index_continuous"] for v in data.technical.values())
    originals = [data.technical[k]["max_gap_s"] for k in data.originals]
    out["max_gap_in_originals_s"] = max(originals)
    out["damaged_images"] = int(s["damaged_images"].sum())
    out["hand_frames"] = int(s["hand_frames"].sum())
    out["corner_hand_s"] = s["corner_hand_s"].sum()
    out["corner_hand_sessions"] = int((s["corner_hand_s"] > 0).sum())
    return out


def start_summary(data: Data) -> dict:
    """Part D: where the cubes lie before they are grasped."""
    s, layouts = data.starts, data.layouts
    cells = grid(s)
    shuffled = s["session"].isin(SHUFFLED)
    first = s["session"].isin(FIRST_DAY)
    s = s.assign(
        distance=np.hypot(s["right"], s["front"]), turned=s["turn"].where(s["clear"] > CLEAR)
    )
    out = {
        "n": len(s),
        "from_camera": (s["from"] == "camera").mean(),
        "by_colour": {c: int((s["cube"] == k).sum()) for k, c in enumerate(COLOURS)},
        "right_of_x": shares(s, s["right"] > 0),
        "toward_robot": shares(s, s["front"] < 0),
        "distance": compare(s, "distance"),
        "nearest": compare(s, "nearest"),
        "rim": compare(s, "rim"),
        "turn": spread(s, "turned"),
        "turn_quarters": np.histogram(s["turned"].dropna(), [0, 22.5, 45, 67.5, 90])[0].tolist(),
        "coverage": coverage(cells),
        "coverage_25dec": coverage(cells | {"count": grid_counts(s[first])}),
        "coverage_later": coverage(cells | {"count": grid_counts(s[~first])}),
        "colour_from_place": {
            "shuffled by hand": colour_from_place(s[shuffled]),
            "as they fell": colour_from_place(s[~shuffled]),
            "all": colour_from_place(s),
        },
        "order": {
            "shuffled by hand": orders(layouts[layouts["session"].isin(SHUFFLED)]),
            "as they fell": orders(layouts[~layouts["session"].isin(SHUFFLED)]),
        },
        "landing": landing(data.pushes, cells),
        "test_layouts": tested_layouts(s),
        "by_colour_quality": {c: grasp_quality(s[s["cube"] == k]) for k, c in enumerate(COLOURS)},
        "areas": area_quality(s),
        "zones": zone_quality(s).to_dict("records"),
    }
    g = data.grasps[data.grasps["carried"]]
    out["situations"] = {
        name: {"sessions": g[hit]["session"].nunique(), "minutes": g[hit]["handling_s"].sum() / 60}
        | grasp_quality(g[hit])
        for name, hit in situations(g).items()
    }
    at_rim = g[(g["rim"] < 3) & (g["right"] > 0)]
    out["right_rim"] = {
        name: grasp_quality(t) for name, t in at_rim.groupby(at_rim["session"].map(group_of))
    }
    return out


def metrics(data: Data, sessions: pd.DataFrame) -> dict:
    """Everything in results/dataset/metrics.json."""
    follow = pd.DataFrame(control(data.episodes))
    by_joint = follow.groupby("joint", sort=False)
    light = sessions.set_index("session")
    situation = moments(data.episodes, data.phase, data.grasps)
    return {
        "inventory": inventory(data, sessions),
        "technical": technical_summary(data, sessions),
        "prepare_dataset": preparation_total(data) | {"last_10_s": session_ends(data)},
        "training": passes(sessions),
        "success": success(data)
        | {
            "towers": int(sessions["towers"].sum()),
            "towers_per_minute": sessions["towers"].sum() / sessions["minutes"].sum(),
        },
        "time": time_shares(data),
        "transitions": transitions(data),
        "quality": quality(data),
        "control": {
            j: {k: t[k].median() for k in ("error", "error_p95", "delay_ms")} for j, t in by_joint
        },
        "consistency": neighbours(situation),
        "effect_of_25dec": first_day_effect(situation, data.grasps),
        "workspace": workspace(data.episodes),
        "starts": start_summary(data),
        "start_poses": start_poses(data.episodes),
        "light": {
            name: {
                k: [t[k].min(), t[k].max()]
                for k in ("brightness", "red_blue", "brightness_range", "red_blue_range", "shadow")
            }
            for name, t in light.groupby(light.index.map(light_group))
        },
        "cube_colours": cube_colours(data.grasps),
        "visibility": visibility(data.grasps),
        "single_checks": SINGLE_CHECKS,
    }


# ---------------------------------------------------------------- figures

WIDTH = 7.6  # inches, about the text column of the page, so that 9 pt stay readable
INK, MUTED, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
# Checked for red-green colour blindness (OKLab distance under a full simulation: at least 12.6)
GROUP_STYLE = dict(zip(GROUPS, (("#257de0", "o"), ("#f47230", "s"), ("#00b894", "D")), strict=True))
LIGHT_STYLE = dict(
    zip(LIGHT_GROUPS, (("#8c8c8c", "o"), ("#6a4ce2", "D"), ("#f2a600", "s")), strict=True)
)
RED = "#dc3c3d"  # marks what needs attention, always with a shape of its own
STYLE = {
    "figure.dpi": 200,
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "axes.titlepad": 4,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.5,
    "hatch.linewidth": 0.6,
}


def draw(data: Data, sessions: pd.DataFrame, numbers: dict, out: Path) -> None:
    """All figures of docs/dataset.md as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams |= STYLE
    out.mkdir(parents=True, exist_ok=True)
    figures = {
        "sessions": draw_sessions(plt, sessions),
        "start-positions": draw_starts(plt, data, numbers),
        "start-quality": draw_start_quality(plt, data),
        "motion-quality": draw_motion(plt, data, sessions),
        "light": draw_light(plt, data, sessions),
        "prepare": draw_preparation(plt, numbers),
        "start-pose": draw_start_pose(plt, data),
    }
    for name, figure in figures.items():
        path = out / f"{name}.png"
        figure.savefig(path, facecolor="white")
        plt.close(figure)
        if name != "light":  # its photos need more colours
            shrink(path)
        print(f"  {path.name}: {path.stat().st_size / 1000:.0f} kB", file=sys.stderr)


def shrink(path: Path) -> None:
    """256 colours are enough for a chart and make the file several times smaller."""
    from PIL import Image

    with Image.open(path) as image:
        image.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)


def frame(figure, left: float, right: float, top: float, bottom: float, **gaps: float) -> None:
    """Margins around the axes in inches."""
    w, h = figure.get_size_inches()
    figure.subplots_adjust(left / w, bottom / h, 1 - right / w, 1 - top / h, **gaps)


def headline(figure, text: str, below: str) -> None:
    """The message of the figure and, under it, what is shown."""
    w, h = figure.get_size_inches()
    figure.text(0.06 / w, 1 - 0.07 / h, text, va="top", fontsize=11, weight="bold")
    figure.text(0.06 / w, 1 - 0.29 / h, below, va="top", color=MUTED)


def legend_below_headline(figure, *handles_and_labels: list, columns: int) -> object:
    h = figure.get_size_inches()[1]
    return figure.legend(
        *handles_and_labels,
        loc="upper left",
        bbox_to_anchor=(0, 1 - 0.44 / h),
        ncols=columns,
        handlelength=1.1,
    )


def session_axis(ax, sessions: pd.DataFrame, labels: bool = True) -> None:
    """Sessions in order, with a line between two recording days."""
    n = len(sessions)
    ax.set_xlim(-0.7, n - 0.3)
    names = [s.lstrip("s0") for s in sessions["session"]]
    ax.set_xticks(range(n), names if labels else [""] * n, fontsize=7)
    days = sessions["date"].to_numpy(str)
    starts = [0, *(np.where(days[1:] != days[:-1])[0] + 1), n]
    for a, b in zip(starts, starts[1:], strict=False):
        if a:
            ax.axvline(a - 0.5, color=AXIS, lw=0.8)
        if labels:
            ax.annotate(
                f"{int(days[a][-2:])} Dec",
                ((a + b - 1) / 2, 0),
                xytext=(0, -23),
                xycoords=("data", "axes fraction"),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=MUTED,
            )
    if labels:
        ax.annotate(
            "session",
            (0, 0),
            xytext=(-6, -10.5),
            xycoords="axes fraction",
            textcoords="offset points",
            ha="right",
            fontsize=7,
            color=MUTED,
        )


def draw_sessions(plt, s: pd.DataFrame):
    figure, ax = plt.subplots(figsize=(WIDTH, 3.7))
    frame(figure, 0.5, 0.06, 1.05, 0.45)
    x = np.arange(len(s))
    groups = s["session"].map(group_of)
    for name, (colour, _) in GROUP_STYLE.items():
        some = (groups == name).to_numpy()
        label = f"{name}: {s['minutes'][some].sum():.0f} min"
        ax.bar(x[some], s["minutes"][some], 0.68, color=colour, label=label)
    cut = s["cut_minutes"].to_numpy()
    label = f"cut out before: {cut.sum():.0f} min"
    ax.bar(x, cut, 0.68, s["minutes"] + 0.05, color="#d5d5d5", label=label)
    small = (s["verdict"] == "use with cuts").to_numpy()
    top = (s["minutes"] + cut)[small] + 0.45
    label = f"use with cuts: {small.sum()} sessions"
    ax.plot(x[small], top, "v", ms=6.5, color=RED, label=label)
    session_axis(ax, s)
    ax.grid(True)
    ax.set_ylabel("minutes")
    ax.set_ylim(0, 9.6)
    used = s[s["verdict"] != "do not use"]
    headline(
        figure,
        f"{len(used)} of {len(s)} sessions can be used: {used['minutes'].sum():.1f} minutes",
        "Recorded minutes per session. Coloured: used for training.",
    )
    legend_below_headline(figure, columns=3)
    return figure


def draw_table(ax) -> None:
    """Outline of the table as the overhead camera sees it, the robot at the top."""
    outline = table_outline()
    ax.fill(*outline.T, facecolor="#fafafa", lw=0, zorder=0)
    ax.plot(*np.r_[outline, outline[:1]].T, color="#a8a8a8", lw=0.9, zorder=2.5)
    ax.set_aspect("equal")
    ax.set_xlim(-31, 31)
    ax.set_ylim(18.5, -25)
    ax.set_xticks(range(-20, 21, 10))
    ax.set_yticks(range(-20, 11, 10))
    ax.spines[:].set_visible(False)


def draw_starts(plt, data: Data, numbers: dict):
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.patheffects import withStroke

    s = data.starts
    cells = grid(s)
    first = s["session"].isin(FIRST_DAY)
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 5.15), sharex=True, sharey=True)
    frame(figure, 0.45, 0.04, 0.78, 0.78, hspace=0.14, wspace=0.03)
    bounds = [0, 1, 5, 10, 20, 100]
    shades = ["#efefef", "#b6d5f8", "#6aabf1", "#2370cd", "#0e3d7e"]
    colours, norm = ListedColormap(shades), BoundaryNorm(bounds, len(shades))
    edges = np.append(cells["x"] - CELL / 2, cells["x"][-1] + CELL / 2)
    mark = {"marker": "s", "mfc": "white", "mec": RED, "mew": 1.3, "ms": 4.5}
    halo = [withStroke(linewidth=2.2, foreground="white")]
    line = {"arrowprops": {"arrowstyle": "-", "color": INK, "lw": 0.8, "path_effects": halo}}
    line |= {"fontsize": 8, "path_effects": halo}
    for row, (label, some) in enumerate((("25 Dec", first), ("all sessions", first | True))):
        count = grid_counts(s[some])
        for c, name in enumerate(COLOURS):
            ax = axes[row, c]
            draw_table(ax)
            shown = np.ma.masked_where(~cells["inside"] & (count[c + 1] == 0), count[c + 1])
            ax.pcolormesh(edges, edges, shown, cmap=colours, norm=norm, ec="white", lw=0.4)
            own = s[some & (s["cube"] == c)]
            ax.plot(own["right"], own["front"], ".", ms=1.5, color=INK, alpha=0.6, zorder=3)
            ax.plot(0, 0, "x", ms=6, mew=1.8, color=INK, zorder=4)
            tests = [t for t in numbers["starts"]["test_layouts"] if t["cube"] == name]
            tests.sort(key=lambda t: t["right"])
            # their numbers in a row beside them, on the side away from most of the dots
            side = np.sign(np.mean([t["front"] for t in tests]) - own["front"].median())
            level = side * (max(side * t["front"] for t in tests) + 5.5)
            middle = np.mean([t["right"] for t in tests])
            for i, t in enumerate(tests):
                at = t["right"], t["front"]
                ax.plot(*at, **mark, zorder=6)
                place = {"xytext": (middle + 5 * (i - 1), level), "ha": "center", "va": "center"}
                ax.annotate(t["layout"], at, **place, **line, zorder=5)
            ax.set_title(f"{name}, {label}: {len(own)}")
    note = {"va": "center", "fontsize": 7.5, "color": MUTED}
    axes[0, 0].annotate("robot", (0, -20.5), ha="center", **note)
    arrow = {"arrowstyle": "->", "color": MUTED, "lw": 1}
    axes[0, 0].annotate("push", (-1, 13), xytext=(-14, 13), arrowprops=arrow, **note)
    axes[1, 1].set_xlabel("cm to the right of the X")
    figure.supylabel("cm away from the robot (X = 0)", fontsize=9, color=MUTED, x=0.006)
    names = ("none", "1-4 (thin)", "5-9", "10-19", "20 and more")
    keys = [Patch(color=c, label=n) for c, n in zip(shades, names, strict=True)]
    keys.append(plt.Line2D([], [], ls="", **mark, label="cube in test layout 1-3"))
    figure.legend(handles=keys, loc="lower center", ncols=6, handlelength=1, fontsize=8)
    cover = numbers["starts"]
    before, now = (cover[k]["all_right"] for k in ("coverage_25dec", "coverage"))
    headline(
        figure,
        "Later sessions reach many places that the first policies had never seen",
        f"Place of the cube before each grasp, cells of {CELL} cm. Right of the X, "
        f"{before['empty']} of {before['cells']} cells were empty on 25 Dec, now {now['empty']}.",
    )
    return figure


def draw_start_quality(plt, data: Data):
    from matplotlib.colors import BoundaryNorm

    zones = zone_quality(data.starts)
    zones = zones[zones["colour"] == "all"]
    zones = zones.assign(failed=100 * (1 - zones["first_try"]))
    efficiency = "path efficiency of the approach (1 = straight)"
    panels = (
        ("failed", "n", "first closing failed (%)", [0, 5, 10, 15, 20, 100]),
        ("angle", "n_angle", "angle between jaws and cube (degrees)", [0, 4, 6, 8, 10, 45]),
        ("to_lift_s", "n", "time from the last cube to the lift (s)", [0, 3, 3.5, 4, 4.5, 10]),
        ("approach_efficiency", "n", efficiency, [0, 0.4, 0.48, 0.55, 0.62, 1]),
    )
    shades = ["#cce3fd", "#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 6.6), sharex=True, sharey=True)
    frame(figure, 0.45, 0.04, 0.78, 0.62, hspace=0.27, wspace=0.04)
    few = {"fc": "white", "ec": "#a8a8a8", "hatch": "/////", "lw": 0}
    for ax, (column, count, title, bounds) in zip(axes.flat, panels, strict=True):
        draw_table(ax)
        norm = BoundaryNorm(bounds, len(shades))
        order = -1 if title == efficiency else 1  # the only one where a high value is good
        for z in zones.to_dict("records"):
            corner = (z["right"] - ZONE / 2 + 0.15, z["front"] - ZONE / 2 + 0.15)
            look = few if z[count] < THIN else {"fc": shades[::order][norm(z[column])], "lw": 0}
            ax.add_patch(plt.Rectangle(corner, ZONE - 0.3, ZONE - 0.3, **look))
        ax.plot(0, 0, "x", ms=7, mew=2, color=INK, zorder=4)
        ax.set_title(title)
        ax.tick_params(labelbottom=True)
        middle = [f"{a:g}-{b:g}" for a, b in zip(bounds[1:-2], bounds[2:-1], strict=True)]
        names = [f"< {bounds[1]:g}", *middle, f"> {bounds[-2]:g}"]
        keys = [
            plt.Rectangle((0, 0), 1, 1, fc=c, label=n)
            for c, n in zip(shades, names[::order], strict=True)
        ]
        ax.legend(
            handles=keys,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.045),
            ncols=5,
            fontsize=7.5,
            columnspacing=0.9,
            handlelength=1,
            handletextpad=0.3,
        )
    note = {"ha": "center", "va": "center", "fontsize": 8, "color": MUTED}
    axes[0, 0].annotate("robot", (0, -20.5), **note)
    figure.supylabel("cm away from the robot (X = 0)", fontsize=9, color=MUTED, x=0.006)
    figure.supxlabel("cm to the right of the X", fontsize=9, color=MUTED, y=0.008)
    headline(
        figure,
        "Grasps get worse toward the right rim: more oblique, slower, more often missed",
        f"Quality of the grasps in cells of {ZONE:g} cm, all colours. Darker is worse, "
        f"hatched: fewer than {THIN} cases.",
    )
    return figure


def draw_motion(plt, data: Data, sessions: pd.DataFrame):
    g = data.grasps[data.grasps["carried"]]
    figure, axes = plt.subplots(4, 1, figsize=(WIDTH, 6.9), sharex=True)
    frame(figure, 0.5, 0.06, 0.95, 0.45, hspace=0.34)
    rows = (
        (
            "time_ratio",
            None,
            "time per transport (1 = median of s005-s017)",
            (0.5, 1.3),
            cq.MAX_TIME,
        ),
        ("sparc", "sparc", "smoothness (SPARC, higher is smoother)", (-2.4, -1.5), cq.MIN_SPARC),
        ("angle", "angle", "angle between jaws and cube when closing (degrees)", (0, 38), None),
        (
            "efficiency",
            "efficiency",
            "path efficiency of a transport (1 = straight line)",
            (0.2, 0.75),
            None,
        ),
    )
    groups = sessions["session"].map(group_of)
    for ax, (column, detail, title, limits, limit) in zip(axes, rows, strict=True):
        if detail:
            parts = g.groupby("session")[detail].quantile([0.25, 0.5, 0.75]).unstack()
            parts = parts.loc[sessions["session"]].to_numpy()
        middle = sessions[column].to_numpy(float)
        for name, (colour, marker) in GROUP_STYLE.items():
            x = np.where(groups == name)[0]
            if detail:
                ax.vlines(x, parts[x, 0], parts[x, 2], color=colour, lw=1.8, alpha=0.45)
            ax.plot(x, middle[x], marker, ms=5.5, color=colour, mec="white", mew=0.7, label=name)
        if limit is not None:
            ax.axhline(limit, color=MUTED, lw=1.2, ls=(0, (4, 2.7)))
            ax.annotate(
                f"limit {limit:g}",
                (1, limit),
                xycoords=("axes fraction", "data"),
                xytext=(-2, 3),
                textcoords="offset points",
                ha="right",
                fontsize=8,
                color=MUTED,
            )
        ax.set_ylim(*limits)
        ax.set_title(title)
        ax.grid(True)
        session_axis(ax, sessions, labels=ax is axes[-1])
    headline(
        figure,
        "Later sessions are quicker and smoother, and their grasps are straighter",
        "One marker per session (median). Lines: the middle half of its transports or grasps.",
    )
    legend_below_headline(figure, *axes[0].get_legend_handles_labels(), columns=3)
    return figure


def free_table(data: Data, session: str) -> np.ndarray:
    """An image (RGB) of the table with the arm out of the way."""
    tag = next(t for t in data.roots if t.startswith(session))
    jobs = [j for j in video_jobs(data.roots[tag]) if j[0] == "overhead"]
    best = None
    for ep in (e for e in data.episodes if e.session == session):
        frames = wishes(ep, data.events[session, ep.number])["empty"]
        away = [np.hypot(*ep.x[f, :2]) for f in frames]
        if away and (best is None or max(away) > best[0]):
            best = (max(away), ep.number, frames[int(np.argmax(away))])
    return next(img for _, img in frames_at(jobs[best[1]], [best[2]]))[..., ::-1]


def draw_light(plt, data: Data, sessions: pd.DataFrame):
    w, h = WIDTH, 6.75
    figure = plt.figure(figsize=(w, h))
    side = {"left": 0.06 / w, "right": 1 - 0.06 / w}
    top = figure.add_gridspec(1, 3, **side, top=1 - 0.8 / h, bottom=1 - 2.7 / h, wspace=0.03)
    side = {"left": 0.5 / w, "right": 1 - 0.06 / w}
    low = figure.add_gridspec(3, 1, **side, top=1 - 3.05 / h, bottom=0.45 / h, hspace=0.42)
    for k, name in enumerate(LIGHT_GROUPS):
        example = ("s006", "s026", "s029")[k]
        colour, marker = LIGHT_STYLE[name]
        ax = figure.add_subplot(top[k])
        ax.imshow(free_table(data, example))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(f"    {name} ({example})", fontsize=8.5)
        outside = {"transform": ax.transAxes, "clip_on": False}
        ax.plot(0.025, 1.058, marker, ms=6, color=colour, **outside)
    rows = (
        ("brightness", 1, "brightness of the table (0-255)", (100, 200)),
        (
            "brightness_range",
            100,
            "brightness: brightest minus darkest part of the table (%)",
            (0, 70),
        ),
        (
            "red_blue_range",
            100,
            "colour (red / blue): largest difference on the table (%)",
            (-2, 38),
        ),
    )
    groups = sessions["session"].map(light_group)
    axes = [figure.add_subplot(low[k]) for k in range(3)]
    for ax, (column, factor, title, limits) in zip(axes, rows, strict=True):
        for name, (colour, marker) in LIGHT_STYLE.items():
            x = np.where(groups == name)[0]
            value = factor * sessions[column].to_numpy(float)[x]
            ax.plot(x, value, marker, ms=5.5, color=colour, mec="white", mew=0.7)
        ax.set_ylim(*limits)
        ax.set_title(title)
        ax.grid(True)
        session_axis(ax, sessions, labels=ax is axes[-1])
    lamp, side_lamp, daylight = (sessions["minutes"][groups == n].sum() for n in LIGHT_GROUPS)
    headline(
        figure,
        f"{lamp / sessions['minutes'].sum():.0%} of the minutes are in even lamp light",
        f"Even lamp light: {lamp:.0f} min. Side lamp: {side_lamp:.0f} min. "
        f"Daylight: {daylight:.0f} min. One marker per session.",
    )
    return figure


def draw_preparation(plt, numbers: dict):
    effect = numbers["prepare_dataset"]["default"]
    minutes = numbers["time"]["minutes_by_movement"]
    trimmed, idle = (effect[f"{k}_minutes_by_phase"] for k in ("trimmed", "idle"))
    names = [n for n in PHASES if n != "standstill"]
    figure, ax = plt.subplots(figsize=(WIDTH, 3.5))
    frame(figure, 0.85, 0.06, 0.85, 0.42)
    y = np.arange(len(names))
    parts = {
        "kept": ("#c2c2c2", [minutes[n] - trimmed[n] - idle[n] for n in names]),
        "cut at the start or end": ("#f47230", [trimmed[n] for n in names]),
        "dropped as standstill": ("#6a4ce2", [idle[n] for n in names]),
    }
    left = np.zeros(len(names))
    for label, (colour, width) in parts.items():
        label = f"{label}: {sum(width):.1f} min"
        ax.barh(y, width, 0.62, left, color=colour, label=label, ec="white", lw=1)
        left += width
    for k, n in enumerate(names):
        lost = (trimmed[n] + idle[n]) / minutes[n]
        beside = {"xytext": (5, 0), "textcoords": "offset points", "va": "center"}
        box = {"fc": "white", "ec": "none", "pad": 1}
        ax.annotate(f"{lost:.0%} lost", (left[k], k), **beside, fontsize=8.5, bbox=box)
    ax.set_yticks(y, names, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 52)
    ax.set_xlabel("minutes")
    lost = effect["trimmed_minutes"] + effect["idle_minutes"]
    headline(
        figure,
        f"The default values of prepare_dataset.py would drop {lost:.1f} of "
        f"{sum(minutes.values()):.1f} minutes",
        "Minutes per phase of the task, if the script ran on the versions that are used.",
    )
    legend_below_headline(figure, columns=3)
    return figure


def draw_start_pose(plt, data: Data):
    figure, ax = plt.subplots(figsize=(WIDTH, 4.1))
    frame(figure, 0.5, 0.08, 1.02, 0.45)
    rng = np.random.default_rng(0)
    for name in reversed(GROUPS):
        q = np.concatenate([ep.q for ep in data.episodes if group_of(ep.session) == name])
        q = q[folded(q)]
        some = q[rng.permutation(len(q))[:2500]]
        first = name == GROUPS[0]
        look = {"ms": 5.5, "mec": "white", "mew": 0.7} if first else {"ms": 2.4, "mew": 0}
        label = f"recorded, {name}: {len(q) / FPS:.{int(first)}f} s"
        ax.plot(some[:, 3], some[:, 4], "o", color=GROUP_STYLE[name][0], label=label, **look)
    tests = test_poses()
    label = f"start of a policy test on 28 Dec: {len(tests)}"
    ax.plot(tests["wrist_flex"], tests["wrist_roll"], "x", ms=7, mew=1.8, color=INK, label=label)
    ax.set_xlim(30, 90)
    ax.set_ylim(-10, 45)
    ax.set_xlabel("wrist bent (wrist_flex, degrees)")
    ax.set_ylabel("wrist turned (wrist_roll, degrees)")
    ax.grid(True, axis="both")
    handles, labels = ax.get_legend_handles_labels()
    legend = legend_below_headline(figure, handles[::-1], labels[::-1], columns=2)
    for handle in legend.legend_handles:
        handle.set_markersize(6)
    headline(
        figure,
        "All policy tests on 28 Dec started outside the recorded rest poses",
        "Wrist while the arm is folded back. Every dot is one recorded frame.",
    )
    return figure


def plain(value: object) -> object:
    """For JSON: numpy types to Python, four significant digits, no NaN."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.4g}") if np.isfinite(value) else None
    return value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "outputs" / "dataset_analysis",
        help="folder for the results of the videos, not in git (default: %(default)s)",
    )
    p.add_argument("--no-figures", action="store_true", help="numbers only, without matplotlib")
    p.add_argument("--force", action="store_true", help="run even while a recording is running")
    args = p.parse_args()
    if cq.recording_running() and not args.force:
        sys.exit("A recording is running and CPU load disturbs the servo bus. Try again after it.")

    data = measure(args.cache)
    sessions = session_rows(data, args.cache)
    numbers = plain(metrics(data, sessions))
    out = ROOT / "results" / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    table = sessions.apply(lambda c: c.map(plain))
    table.to_csv(out / "sessions.csv", index=False, lineterminator="\n")
    text = json.dumps(numbers, indent=1, ensure_ascii=False)
    (out / "metrics.json").write_text(text + "\n")
    if not args.no_figures:
        draw(data, sessions, numbers, ROOT / "docs" / "assets" / "dataset")
    print(f"{out.relative_to(ROOT)}: {len(sessions)} sessions, {sessions['minutes'].sum():.1f} min")
    print(sessions["verdict"].value_counts().to_string())


if __name__ == "__main__":
    main()
