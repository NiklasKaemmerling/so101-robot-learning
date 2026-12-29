"""Rate recorded sessions as training data: speed, smoothness, consistency, failures, light.

Reads the session datasets of ``collect.py`` (never writes to them) and prints one row per session
plus a verdict. Everything is computed after cutting standstill of 0.5 s and more, so pauses that
are trimmed later do not count against a session.

    time     duration of a cube transport (grasp to release) relative to the reference sessions,
             corrected for distance and stacking level: 1.30 = 30 % slower
    cm/s     mean gripper speed (forward kinematics of the SO-101 URDF)
    SPARC    spectral arc length of the transport speed profile, closer to 0 = smoother
             (Balasubramanian et al. 2015)
    LDLJ     log dimensionless jerk, closer to 0 = smoother
    sub      sub-movements (speed peaks) per transport: stop-and-go corrections
    miss     cubes released away from the stack: dropped or misplaced (not: fallen off afterwards)
    MI       mutual information between joint state and the next second of actions, against the
             other sessions: does the same situation lead to the same action? (after DemInf,
             Hejna et al. 2025). Low = inconsistent with the rest of the data.
    towers   finished and knocked-over towers per minute (overhead camera)
    light    brightness and red/blue ratio of the white table. Shown, not rated: other light is
             wanted variation. Only over- or underexposed images are flagged.

The limits below were set on s001-s017 (2026-12-27): they separate the sorted-out sessions
s001-s004 from the later ones. They are a rule of thumb, not a prediction of the success rate.

Usage:
    uv run python scripts/dataset/check_quality.py stack_cubes                    # all sessions
    uv run python scripts/dataset/check_quality.py stack_cubes -s s018 s019  # these, with details
    uv run python scripts/dataset/check_quality.py stack_cubes --no-video  # joint data only, fast
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recording"))
from collect import load_robot, task_dir

FPS = 30.0
CAMERAS = ("overhead", "wrist")
WORKERS = 6
CACHE_VERSION = 9

# --- stack_cubes: what a transport looks like (gripper in %, positions in cm, robot base frame)
GRIP_ON_CUBE = (12.2, 17.0)  # follower opening while a cube is between the jaws
MIN_SQUEEZE = 0.2  # leader closes further than the cube lets the follower; equal = no cube
STACK_XY = (22.5, 3.8)  # the X on the table
STACK_RADIUS = 3.5
LEVEL_Z = (-0.55, 1.5)  # release height: red below, yellow between, green above

# Transport time of s005-s017: log(t) = REF @ [1, log(distance), is_yellow, is_green]
REF_TIME = (0.839, 0.186, 0.006, 0.061)

# --- limits for the verdict
MAX_TIME = 1.2
MIN_SPARC = -2.15
MAX_MISS = 0.10
MIN_MI = 0.8
MIN_SESSIONS_FOR_MI = 8  # MI compares with the other sessions, too few make it meaningless
MIN_TRANSPORTS = 10
MAX_GAP_S = 0.5
TABLE_RANGE = (90, 235)  # brightness of the white table
MAX_CLIPPED = 0.03
HAND_AREA = 700  # skin-coloured pixels at 320x240: cubes, shadows < 600, hands mostly > 1500
CORNER_AREA = 20  # the same in CORNER, for skin that reaches the right image edge as an arm does
CORNER_AREA_INSIDE = 100  # and for other skin there: the housing of the wrist camera has up to 35
SKIN_RED = (10, 30)  # Lab a* of skin: brown shadows of a warm lamp are below, the red cube above
TOP_LEFT_AREA = 50  # the same in TOP_LEFT, where brown cardboard needs stricter limits:
TOP_LEFT_RED = (14, 30)  # Lab a* (cardboard is mostly below, and skin is not more yellow than red)
TOP_LEFT_MIN_L = 70  # there
SKIN_MIN_L = 45  # darker pixels in CORNER have no reliable colour
MIN_CUBES_SEEN = 0.6  # below this the towers are not counted reliably


# ---------------------------------------------------------------- signals


def lowpass(x: np.ndarray, fc: float = 5.0) -> np.ndarray:
    """Zero-phase 2nd order Butterworth (forward and backward), applied in the frequency domain."""
    pad = min(len(x) - 1, 60)
    ext = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2 : -pad - 2 : -1]])
    f = np.fft.rfftfreq(len(ext), 1 / FPS)
    warped = np.tan(np.pi * np.minimum(f, FPS / 2 - 1e-6) / FPS) / np.tan(np.pi * fc / FPS)
    gain = 1 / (1 + warped**4)
    out = np.fft.irfft(np.fft.rfft(ext, axis=0) * gain[:, None], n=len(ext), axis=0)
    return out[pad : pad + len(x)]


def _origin(xyz: tuple, rpy: tuple) -> np.ndarray:
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    t = np.eye(4)
    t[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    t[:3, 3] = xyz
    return t


# Joint origins of the official URDF (TheRobotStudio/SO-ARM100, so101_new_calib.urdf)
_PI = np.pi
_JOINTS = [
    _origin((0.0388353, 0, 0.0624), (_PI, 0, -_PI)),  # shoulder_pan
    _origin((-0.0303992, -0.0182778, -0.0542), (-_PI / 2, -_PI / 2, 0)),  # shoulder_lift
    _origin((-0.11257, -0.028, 0), (0, 0, _PI / 2)),  # elbow_flex
    _origin((-0.1349, 0.0052, 0), (0, 0, -_PI / 2)),  # wrist_flex
    _origin((0, -0.0611, 0.0181), (_PI / 2, 0.0486795, _PI)),  # wrist_roll
]
_GRIPPER = _origin((-0.0079, -0.000218121, -0.0981274), (0, _PI, 0))


def gripper_position(q: np.ndarray) -> np.ndarray:
    """Joint angles in degrees (n, >=5) -> gripper position in cm (n, 3)."""
    t = np.tile(np.eye(4), (len(q), 1, 1))
    for i, origin in enumerate(_JOINTS):
        a = np.deg2rad(q[:, i])
        r = np.tile(np.eye(4), (len(q), 1, 1))
        r[:, 0, 0], r[:, 0, 1], r[:, 1, 0], r[:, 1, 1] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
        t = t @ origin @ r
    return (t @ _GRIPPER)[:, :3, 3] * 100


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0], strict=True))


def sparc(v: np.ndarray, fc: float = 10.0, threshold: float = 0.05) -> float:
    n = int(2 ** (np.ceil(np.log2(len(v))) + 4))
    f = np.arange(n) * FPS / n
    m = np.abs(np.fft.fft(v, n))
    m = (m / m.max())[f <= fc]
    f = f[f <= fc]
    k = np.where(m >= threshold)[0]
    f, m = f[k[0] : k[-1] + 1], m[k[0] : k[-1] + 1]
    return float(-np.sum(np.hypot(np.diff(f) / (f[-1] - f[0]), np.diff(m))))


def ldlj(v: np.ndarray) -> float:
    jerk = np.diff(v, 2) * FPS**2
    return float(-np.log((len(v) / FPS) ** 3 / v.max() ** 2 * np.sum(jerk**2) / FPS))


def count_peaks(v: np.ndarray, prominence: float) -> int:
    v = np.r_[0, v, 0]
    count = 0
    for i in np.where((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]))[0] + 1:
        higher_left = np.where(v[:i] > v[i])[0]
        higher_right = np.where(v[i + 1 :] > v[i])[0]
        left = v[(higher_left[-1] if len(higher_left) else 0) : i + 1].min()
        right = v[i : (i + 1 + higher_right[0] if len(higher_right) else len(v))].min()
        count += v[i] - max(left, right) >= prominence
    return count


# ---------------------------------------------------------------- one session, joint data


def moving_frames(q: np.ndarray, speed: np.ndarray, min_still_s: float = 0.5) -> np.ndarray:
    """False where a standstill of >= min_still_s would be cut (0.1 s stays on each side)."""
    dq = np.abs(np.gradient(lowpass(q), 1 / FPS, axis=0))
    moving = (speed > 1) | (dq[:, :5].max(1) > 3) | (dq[:, 5] > 5)
    keep = np.ones(len(q), bool)
    for a, b in runs(~moving):
        if b - a >= max(7, round(min_still_s * FPS)):
            keep[a + 3 : b - 3] = False
    return keep


def grasps(q: np.ndarray, a: np.ndarray) -> list[tuple[int, int]]:
    """Frame ranges in which the gripper holds a cube.

    The opening alone is not enough: the tower is often knocked over with an empty gripper that is
    just as far closed, and after a release it may open by 1-2 % only.
    """
    grip = lowpass(q[:, 5:6])[:, 0]
    still = np.abs(np.gradient(grip, 1 / FPS)) < 4
    squeeze = pd.Series(q[:, 5] - a[:, 5]).rolling(5, center=True, min_periods=1).median().values
    on_cube = (grip > GRIP_ON_CUBE[0]) & (grip < GRIP_ON_CUBE[1])
    merged: list[list[int]] = []
    for i, j in runs(on_cube & still & (squeeze > MIN_SQUEEZE)):
        if merged and i - merged[-1][1] <= 6:
            merged[-1][1] = j
        else:
            merged.append([i, j])
    return [(i, j) for i, j in merged if j - i >= 15]


def analyse_joints(root: Path) -> dict:
    files = sorted((root / "data").rglob("*.parquet"))
    columns = ["episode_index", "index", "observation.state", "action", "raw.timestamps"]
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in files]).sort_values("index")
    episode = df["episode_index"].to_numpy()
    state = np.stack(df["observation.state"].to_numpy()).astype(float)
    action = np.stack(df["action"].to_numpy()).astype(float)
    tick = np.stack(df["raw.timestamps"].to_numpy())[:, 0]
    transports, speeds, gaps = [], [], []
    mi_state, mi_action, mi_episode = [], [], []
    for e in np.unique(episode):
        q, a, t = state[episode == e], action[episode == e], tick[episode == e]
        if len(q) < 90:
            continue
        gaps.append(np.diff(t).max())
        x = lowpass(gripper_position(q))
        speed = np.linalg.norm(np.gradient(x, 1 / FPS, axis=0), axis=1)
        keep = moving_frames(q, speed)
        speeds.append(speed[keep])
        for i, j in grasps(q, a):
            k, path = keep[i:j], x[i:j]
            v = speed[i:j][k]
            moved, lifted = np.linalg.norm(path[-1] - path[0]), np.ptp(path[:, 2])
            if len(v) < 12 or moved <= 4 or lifted <= 3:
                continue  # touched or re-gripped, not carried
            if j >= len(q) - 3:
                continue  # cut off by the end of the episode
            end = path[-1]
            transports.append(
                {
                    "episode": int(e),
                    "t": i / FPS,
                    "seconds": k.sum() / FPS,
                    "distance": np.linalg.norm(path[k][-1, :2] - path[k][0, :2]),
                    "placed": np.hypot(end[0] - STACK_XY[0], end[1] - STACK_XY[1]) < STACK_RADIUS,
                    "x": end[0],
                    "y": end[1],
                    "z": end[2],
                    "sparc": sparc(v),
                    "ldlj": ldlj(v),
                    "sub": count_peaks(v, max(0.1 * v.max(), 1.0)),
                }
            )
        # state -> leader motion over the next second (10 points), on the trimmed episode
        qk, ak = q[keep], a[keep]
        idx = np.arange(0, len(qk) - 30, 2)
        if len(idx):
            chunk = np.stack([ak[idx + h] for h in range(3, 31, 3)], 1) - qk[idx][:, None]
            mi_state.append(qk[idx])
            mi_action.append(chunk)
            mi_episode.append(np.full(len(idx), e))
    return {
        "minutes": len(df) / FPS / 60,
        "episodes": len(np.unique(episode)),
        "cut": 1 - sum(map(len, speeds)) / len(df),
        "speed": float(np.concatenate(speeds).mean()),
        "max_gap": float(max(gaps)),
        "transports": pd.DataFrame(transports),
        "mi": tuple(map(np.concatenate, (mi_state, mi_action, mi_episode))),
    }


def time_features(t: pd.DataFrame) -> np.ndarray:
    yellow = (t["z"] > LEVEL_Z[0]) & (t["z"] <= LEVEL_Z[1])
    log_distance = np.log(t["distance"].clip(lower=1))
    return np.c_[np.ones(len(t)), log_distance, yellow, t["z"] > LEVEL_Z[1]].astype(float)


# ---------------------------------------------------------------- consistency across sessions


def mutual_information(sessions: dict[str, tuple], rounds: int = 15) -> dict[str, float]:
    """KSG estimate per session; neighbours from the same episode are excluded."""
    names = list(sessions)
    label = np.concatenate([np.full(len(s[0]), i) for i, s in enumerate(sessions.values())])
    state = np.concatenate([s[0] for s in sessions.values()])
    chunk = np.concatenate([s[1] for s in sessions.values()])
    episode = np.concatenate([s[2] for s in sessions.values()]) + 10_000 * label

    def project(x: np.ndarray, dims: int) -> np.ndarray:
        x = x - x.mean(0)
        return x @ np.linalg.svd(np.cov(x.T))[0][:, :dims]

    x = project(state / state.std(0), 6)
    y = project((chunk / chunk.std((0, 1))).reshape(len(chunk), -1), 6)
    y /= y[:, 0].std()
    n_max = 200 * len(names) + 2
    digamma = np.r_[np.nan, -np.euler_gamma, -np.euler_gamma + np.cumsum(1 / np.arange(1, n_max))]
    rng = np.random.default_rng(0)
    rows = [np.where(label == i)[0] for i in range(len(names))]
    totals = np.zeros(len(names))
    for _ in range(rounds):
        pick = np.concatenate([rng.choice(r, min(200, len(r)), replace=False) for r in rows])
        same = episode[pick][:, None] == episode[pick][None]
        dx = np.abs(x[pick][:, None] - x[pick][None]).max(2)
        dy = np.abs(y[pick][:, None] - y[pick][None]).max(2)
        dx[same] = dy[same] = np.inf
        radius = np.sort(np.maximum(dx, dy), 1)[:, 4:5]  # 5th neighbour
        nx, ny = (dx < radius).sum(1), (dy < radius).sum(1)
        mi = digamma[5] + digamma[(~same).sum(1)] - digamma[nx + 1] - digamma[ny + 1]
        totals += [mi[label[pick] == i].mean() for i in range(len(names))]
    return dict(zip(names, totals / rounds, strict=True))


# ---------------------------------------------------------------- cameras

TABLE = [[20, 60], [215, 60], [260, 95], [385, 95], [450, 50], [600, 40], [625, 250], [560, 400]]
TABLE += [[330, 455], [120, 410], [5, 290]]
# Behind the cardboard at the top right, where the arm comes in
CORNER = ((480, 0), (640, 0), (640, 60), (628, 38), (560, 20), (480, 10))
YELLOW_MAX_AREA = 2000  # px; more than one cube can show, so sunlit table or a hand is in it
YELLOW_DAYLIGHT = ((14, 135, 80), (32, 255, 255))  # only the cube is this colourful
# Where a hand reaches in from the top left, over the cardboard and the table strip above TABLE
TOP_LEFT = ((16, 0), (215, 0), (215, 100), (16, 100))
TABLE_WHITE = 153.0  # of the first sessions, for which the colour limits were chosen


def balance(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image scaled so that the white table is neutral and equally bright, and the table colour."""
    import cv2

    table = np.median(img[::4, ::4][mask[::4, ::4] > 0], axis=0)
    levels = np.arange(256)[:, None] * (TABLE_WHITE / np.maximum(table, 1))
    lut = np.clip(levels, 0, 255).astype(np.uint8)[:, None]
    return cv2.LUT(img, lut), table


def find_cubes(img: np.ndarray, mask: np.ndarray) -> tuple[list[float], np.ndarray]:
    """Red, yellow, green cube as x, y, area each, and the colour (BGR) of the white table.

    The image is scaled so that the table is neutral and equally bright, so the colour limits hold
    for other light as well.
    """
    import cv2

    balanced, table = balance(img, mask)
    hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)

    def limits(low: tuple, high: tuple) -> np.ndarray:
        return cv2.inRange(hsv, low, high)

    yellow = limits((10, 76, 121), (32, 255, 255)) | limits((10, 39, 191), (32, 255, 255))
    if cv2.countNonZero(yellow & mask) > YELLOW_MAX_AREA:
        yellow = limits(*YELLOW_DAYLIGHT)
    masks = (
        limits((0, 121, 71), (7, 255, 255)) | limits((166, 121, 71), (180, 255, 255)),
        yellow,
        limits((50, 71, 26), (95, 255, 169)),
    )
    out: list[float] = []
    for m in masks:
        m = cv2.morphologyEx(m & mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, _, stats, centre = cv2.connectedComponentsWithStats(m)
        best = 1 + int(np.argmax(stats[1:, 4])) if len(stats) > 1 else 0
        if best and stats[best, 4] > 60:
            out += [*centre[best], float(stats[best, 4])]
        else:
            out += [np.nan, np.nan, 0.0]
    return out, table


def hands_in(img: np.ndarray) -> tuple[bool, bool]:
    """Is a hand on the table, and is one or a bare arm in the corner behind it (BGR overhead)?

    Only the hand on the table moves cubes. In the corner it is mostly the one on the leader arm.
    A hand that reaches in from the top left counts as on the table.
    """
    import cv2

    def areas(skin: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Size of every skin-coloured area, and whether it reaches the right image edge."""
        skin = cv2.morphologyEx(skin & mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        x, _, width, _, size = cv2.connectedComponentsWithStats(skin)[2][1:].T
        return size, x + width >= 319

    small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    table, corner, top_left = np.zeros((3, 240, 320), np.uint8)
    cv2.fillPoly(table, [np.array(TABLE) // 2], 255)
    cv2.fillPoly(corner, [np.array(CORNER) // 2], 255)
    cv2.fillPoly(top_left, [np.array(TOP_LEFT) // 2], 255)
    light, red, yellow = cv2.split(cv2.cvtColor(balance(small, table)[0], cv2.COLOR_BGR2LAB))
    skin = cv2.inRange(red, 128 + SKIN_RED[0], 128 + SKIN_RED[1])
    on_table = (areas(skin, table)[0] > HAND_AREA).any()
    pink = cv2.inRange(red, 128 + TOP_LEFT_RED[0], 128 + TOP_LEFT_RED[1])
    pink &= cv2.inRange(light, TOP_LEFT_MIN_L, 255) & cv2.compare(yellow, red, cv2.CMP_LE)
    on_table |= (areas(pink, top_left)[0] > TOP_LEFT_AREA).any()
    size, at_edge = areas(skin & cv2.inRange(light, SKIN_MIN_L, 255), corner)
    in_corner = (size > np.where(at_edge, CORNER_AREA, CORNER_AREA_INSIDE)).any()
    return bool(on_table), bool(in_corner)


def count_towers(track: np.ndarray, seconds: np.ndarray) -> int:
    """Green stands above red on the stack; a tower counts once it is gone together with yellow."""

    def smooth(column: int) -> np.ndarray:
        return pd.Series(track[:, column]).rolling(5, center=True, min_periods=1).median().values

    rx, ry, yx, yy, ya, gx, gy, ga = (smooth(c) for c in (0, 1, 3, 4, 5, 6, 7, 8))
    on_stack = np.hypot(rx - 320, ry - 250) < 70
    full = (np.abs(gx - rx) < 30) & (ry - gy > 35) & (ry - gy < 80) & on_stack & (ga > 350)
    two = (np.abs(yx - rx) < 25) & (ry - yy > 18) & (ry - yy < 50) & (ya > 600) & ~full
    ends: list[int] = []
    for a, b in runs(full):
        if b - a < 3:
            continue
        gap = seconds[a] - seconds[ends[-1] - 1] if ends else np.inf
        if gap < 5 or (gap < 14 and two[ends[-1] : a].sum() >= 3):
            ends[-1] = b  # green was picked up again, the tower did not fall
        else:
            ends.append(b)
    return len(ends)


def analyse_video(job: tuple) -> dict:
    """One episode of one camera: tower count and light."""
    import av
    import cv2

    os.nice(10)
    cv2.setNumThreads(1)
    camera, path, start, length = job
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [np.array(TABLE)], 255)
    every = 6 if camera == "overhead" else 60
    track, seconds, table, clipped, bright = [], [], [], [], []
    hands = 0
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.codec_context.skip_frame = "NONKEY"  # every 2nd frame is a key frame
        container.seek(int(max(0, start - 0.2) / stream.time_base), stream=stream)
        due = 0
        for frame in container.decode(stream):
            i = round((frame.time - start) * FPS)
            if i >= length:
                break
            if i < due:
                continue
            due = i - i % every + every
            img = frame.to_ndarray(format="bgr24")
            if camera == "overhead":
                cubes, colour = find_cubes(img, mask)
                track.append(cubes)
                table.append(colour)
                seconds.append(i / FPS)
                hands += hands_in(img)[0]
            if len(track) % 10 <= 1:  # every 2 s is enough for the light
                bright.append(img[::4, ::4].mean())
                clipped.append((img[::4, ::4].min(2) >= 250).mean())
    out = {"camera": camera, "bright": float(np.mean(bright)), "clipped": float(np.mean(clipped))}
    if camera == "overhead":
        t = np.array(track)
        out["towers"] = count_towers(t, np.array(seconds))
        out["cubes_seen"] = float((np.isfinite(t[:, [0, 3, 6]]).sum(1) >= 2).mean())
        out["table"] = np.median(table, axis=0).tolist()
        out["hands_s"] = hands * every / FPS
    return out


def video_jobs(root: Path) -> list[tuple]:
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    episodes = pd.concat([pd.read_parquet(f) for f in files])
    jobs = []
    for cam in CAMERAS:
        key = f"videos/observation.images.{cam}"
        for _, e in episodes.iterrows():
            chunk, file = int(e[f"{key}/chunk_index"]), int(e[f"{key}/file_index"])
            path = root / key / f"chunk-{chunk:03d}" / f"file-{file:03d}.mp4"
            jobs.append((cam, str(path), float(e[f"{key}/from_timestamp"]), int(e["length"])))
    return jobs


def analyse_videos(roots: dict[str, Path], cache_dir: Path) -> dict[str, dict]:
    """Light and towers per session; results are cached, decoding takes a few seconds each."""
    results, todo = {}, {}
    for name, root in roots.items():
        jobs = video_jobs(root)
        stamps = sorted({(p, Path(p).stat().st_mtime_ns) for _, p, *_ in jobs})
        key = json.dumps([CACHE_VERSION, stamps, len(jobs)])
        cache = cache_dir / f"{name}.json"
        cached = json.loads(cache.read_text()) if cache.exists() else {}
        if cached.get("key") == key:
            results[name] = cached["result"]
        else:
            todo[name] = (key, cache, jobs)
    if not todo:
        return results
    print(f"Reading the videos of {len(todo)} session(s) ...", file=sys.stderr)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        parts = {
            name: pool.map_async(analyse_video, jobs, chunksize=1)
            for name, (_, _, jobs) in todo.items()
        }
        for name, (key, cache, _) in todo.items():  # saved one by one: an abort loses little
            mine = parts[name].get()
            over = [p for p in mine if p["camera"] == "overhead"]
            b, _, r = np.mean([p["table"] for p in over], axis=0)
            clipped = {c: max(p["clipped"] for p in mine if p["camera"] == c) for c in CAMERAS}
            results[name] = {
                "towers": sum(p["towers"] for p in over),
                "hands_s": round(sum(p["hands_s"] for p in over), 1),
                "cubes_seen": float(np.mean([p["cubes_seen"] for p in over])),
                "table": float(np.mean([p["table"] for p in over])),
                "red_blue": float(r / b),
                "clipped": clipped,
                "wrist": float(np.mean([p["bright"] for p in mine if p["camera"] == "wrist"])),
            }
            cache.write_text(json.dumps({"key": key, "result": results[name]}))
    return results


# ---------------------------------------------------------------- report


def find_sessions(tdir: Path) -> dict[str, Path]:
    """All sessions including the sorted-out ones in Bad/, by short name (s001)."""
    found = {}
    for p in sorted((tdir / "sessions").glob(f"**/{tdir.name}_s[0-9][0-9][0-9]")):
        info = p / "meta" / "info.json"
        if info.exists() and json.loads(info.read_text()).get("total_episodes", 0):
            found[p.name.rsplit("_", 1)[1]] = p
    return dict(sorted(found.items()))


def recording_running() -> bool:
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = p.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"record" in args and any(a.endswith(b"collect.py") for a in args):
            return True
    return False


def rate(joints: dict, mi: float | None, video: dict | None) -> tuple[dict, list[str], list[str]]:
    """Table row, reasons against the session as training data, and hints."""
    t = joints["transports"]
    placed = t[t["placed"]] if len(t) else t
    row = {"min": joints["minutes"], "cut": joints["cut"], "cm/s": joints["speed"], "n": len(t)}
    problems, hints = [], []
    if len(placed):
        expected = time_features(placed) @ np.array(REF_TIME)
        row["time"] = float(np.exp(np.median(np.log(placed["seconds"]) - expected)))
        row |= {k: float(placed[k].median()) for k in ("sparc", "ldlj", "sub")}
        row["miss"] = 1 - len(placed) / len(t)
        if row["time"] > MAX_TIME:
            problems.append(f"slow ({row['time']:.2f}x)")
        if row["sparc"] < MIN_SPARC:
            problems.append("jerky")
        if row["miss"] > MAX_MISS and len(t) - len(placed) >= 2:
            problems.append(f"{len(t) - len(placed)} of {len(t)} cubes dropped/misplaced")
    if mi is not None:
        row["mi"] = mi
        if mi < MIN_MI:
            problems.append("inconsistent with the other sessions")
    if len(placed) < MIN_TRANSPORTS:
        hints.append(f"only {len(placed)} transports, values uncertain")
    if joints["max_gap"] > MAX_GAP_S:
        problems.append(f"recording gap of {joints['max_gap']:.1f} s")
    if video:
        row |= {"table": video["table"], "r/b": video["red_blue"]}
        if not TABLE_RANGE[0] <= video["table"] <= TABLE_RANGE[1]:
            problems.append("too dark" if video["table"] < TABLE_RANGE[0] else "too bright")
        for cam, share in video["clipped"].items():
            if share > MAX_CLIPPED:
                problems.append(f"{cam} overexposed ({share:.0%} white)")
        if video["hands_s"]:
            hints.append(f"hands on the table for {video['hands_s']:.0f} s")
        if video["cubes_seen"] >= MIN_CUBES_SEEN:
            row["towers"] = video["towers"] / joints["minutes"]
        else:
            hints.append(f"cubes seen in only {video['cubes_seen']:.0%} of frames: no tower count")
    return row, problems, hints


COLUMNS = {
    "min": "{:.1f}",
    "cut": "{:.0%}",
    "n": "{:.0f}",
    "time": "{:.2f}",
    "cm/s": "{:.1f}",
    "sparc": "{:.2f}",
    "ldlj": "{:.1f}",
    "sub": "{:.0f}",
    "miss": "{:.0%}",
    "mi": "{:.2f}",
    "towers": "{:.1f}",
    "table": "{:.0f}",
    "r/b": "{:.2f}",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("task", nargs="?", default="stack_cubes", choices=["stack_cubes"])
    p.add_argument("-s", "--sessions", nargs="+", default=[], help="show only these, e.g. s018")
    p.add_argument("--no-video", action="store_true", help="skip towers and light")
    p.add_argument("--force", action="store_true", help="run even while a recording is running")
    args = p.parse_args()

    if recording_running() and not args.force:
        sys.exit("A recording is running and CPU load disturbs the servo bus. Try again after it.")
    tdir = task_dir(load_robot(), args.task)
    roots = find_sessions(tdir)
    wanted = {s.rsplit("_", 1)[-1] for s in args.sessions} or set(roots)
    if missing := wanted - set(roots):
        sys.exit(f"No session with episodes: {', '.join(sorted(missing))}")

    joints = {}
    for name, root in roots.items():
        try:
            joints[name] = analyse_joints(root)
        except (OSError, ValueError, KeyError) as e:  # e.g. not closed properly
            print(f"{name}: not readable, skipped ({e})", file=sys.stderr)
    mi = {}
    if len(joints) >= MIN_SESSIONS_FOR_MI:
        mi = mutual_information({n: j["mi"] for n, j in joints.items()})
    shown = {n: roots[n] for n in joints if n in wanted}
    videos = {} if args.no_video else analyse_videos(shown, tdir / "quality")

    print("       " + "".join(f"{c:>8}" for c in COLUMNS) + "   verdict")
    for name, root in shown.items():
        row, problems, hints = rate(joints[name], mi.get(name), videos.get(name))
        cells = "".join(f"{f.format(row[c]) if c in row else '-':>8}" for c, f in COLUMNS.items())
        verdict = "GOOD" if not problems else "CHECK" if len(problems) == 1 else "POOR"
        sorted_out = "  [sorted out]" if root.parent.name == "Bad" else ""
        print(f"{name:<7}{cells}   {verdict:<6}{'; '.join(problems + hints)}{sorted_out}")
    if args.sessions:
        for name in shown:
            t = joints[name]["transports"]
            for m in t[~t["placed"].astype(bool)].itertuples() if len(t) else []:
                print(
                    f"{name} episode {m.episode}: cube picked up at {m.t:.0f} s was released at "
                    f"x {m.x:.0f}, y {m.y:.0f}, z {m.z:.0f} cm, away from the stack"
                )


if __name__ == "__main__":
    main()
