"""Label subtasks and outcomes of cube stacking recordings from the overhead camera.

Usage: python scripts/evaluation/label_eval.py <dataset folder> [<dataset folder> ...] [--video] [--timeout 60] [--mark 158 118]

A cube counts as placed only when the camera shows it: right color, at the marked spot, at the height of its level,
fully visible, and no gripper jaw beside it, for 0.3 s. The gripper signal is only used to count grasps.

Follows the loop "red on the mark, yellow on red, green on top, knock over" and writes into each dataset folder
  eval/subtasks.csv   one row per subtask: start, end, outcome, number of grasps
  eval/summary.json   success rates and times
  eval/labels.mp4     with --video: overhead video at 4x speed with the labels drawn in, to check them by eye
Outcomes: success, collapse (an already placed cube was lost), timeout (no result in time; the next try starts then),
hand (a person reached into the picture). The subtask that is running when the recording stops is "unfinished".
"hand" and "unfinished" do not count. Cubes placed by hand are no success, and a tower counts only if no hand helped
since its loop began.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

W, H, FPS, STEP = (
    320,
    240,
    30,
    3,
)  # image size for tracking; look at every 3rd frame (10 per second)
HZ = FPS / STEP
SUBTASKS = ["place red", "place yellow", "place green", "knock over"]
CLOSED, OPEN = 17.0, 22.0  # gripper position: about 14.5 when it holds a cube
# Daylight tints the white table and the shadows yellow, over a larger area than a cube has. The cube itself is far more
# yellow then: its blue is about 0.35 of its red, on the table 0.6 or more. In lamp light the cube can be pale as well,
# but never more than 420 pixels are, so nothing changes there.
PALE, TINTED = 0.56, 450


def cube_masks(f):
    r, g, b = (f[..., i].astype(np.int16) for i in range(3))
    red = ((r > g + 45) & (r > b + 25) & (r > 90)) | ((r > 60) & (r > 1.7 * g) & (r > 1.4 * b))
    yellow = (r > b + 38) & (g > b + 15) & (r > g + 8) & (r < g + 60) & (r > 100) & ~red
    green = (g > r + 12) & (g > b - 2) & (g < 130) & (g > 30)
    yy, xx = np.mgrid[:H, :W]
    table = (yy > 50) & (yy < 212) & (xx > 25) & (xx < 298)
    red, yellow, green = (m & table for m in (red, yellow, green))
    pale = yellow & (b > PALE * r)
    yellow &= ~(pale & (pale.sum((1, 2), keepdims=True) > TINTED))
    return [red, yellow, green]


def densest(m, w=18):
    """Center and pixel count of the fullest cube-sized window, per frame."""
    c = np.pad(m.astype(np.int32).cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    s = c[:, w:, w:] - c[:, :-w, w:] - c[:, w:, :-w] + c[:, :-w, :-w]
    flat = s.reshape(len(m), -1)
    y, x = np.divmod(flat.argmax(1), s.shape[2])
    return np.stack([x + w / 2, y + w / 2, flat.max(1)], 1)


def hand(f):
    """Is a person's hand in the picture? Fullest 40x40 window of skin color: hands 600 to 1600 pixels, cubes below 450."""
    r, g, b = (f[..., i].astype(np.int16) for i in range(3))
    skin = (
        (r > 1.25 * g)
        & (r < 2.6 * g)
        & (r > g + 18)
        & (r > b + 8)
        & (b > g - 12)
        & (b < 1.45 * g)
        & (r > 55)
    )
    skin[:, :50] = skin[:, 212:] = skin[:, :, :25] = skin[:, :, 298:] = (
        False  # the rim of the table is brown
    )
    return densest(skin, 40)[:, 2] > 550


def look(f, mark):
    """Per frame and cube: x, y, visible pixels, dark pixels (gripper jaw) beside it.
    And per frame: is the arm away from the mark, is a hand in the picture?"""
    masks = cube_masks(f)
    v = f.astype(np.int16)
    dark = (v.max(-1) < 125) & (v.max(-1) - v.min(-1) < 22) & ~masks[2]
    pos = np.stack([densest(m) for m in masks], 1)
    jaw = np.zeros((len(f), 3))
    for i, k in np.argwhere(pos[..., 2] > 40):
        x, y = pos[i, k, :2].astype(int)
        jaw[i, k] = max(
            dark[i, y - 9 : y + 7, max(x - 22, 0) : x - 13].sum(),
            dark[i, y - 9 : y + 7, x + 13 : x + 22].sum(),
        )
    x, y = (round(c) for c in mark)
    ring = dark[:, y - 52 : y + 28, x - 38 : x + 40].copy()
    ring[:, 24:78, 18:60] = False
    return np.concatenate([pos, jaw[..., None]], 2), ring.sum((1, 2)) < 25, hand(f)


def track(root, mark):
    """What the overhead camera shows and the gripper position, 10 times per second."""
    data = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    grip = np.stack(data["observation.state"])[:, 5]
    cubes, clear, hands, index, offset = [], [], [], [], 0
    for video in sorted((root / "videos/observation.images.overhead").rglob("*.mp4")):
        out = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                video,
                "-vf",
                f"scale={W}:{H}:flags=area",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdout=subprocess.PIPE,
        ).stdout
        while chunk := out.read(W * H * 3 * STEP * 100):
            f = np.frombuffer(chunk, np.uint8).reshape(-1, H, W, 3)
            c, away, h = look(f[::STEP], mark)
            cubes.append(c)
            clear.append(away)
            hands.append(h)
            index.append(offset + np.arange(len(f))[::STEP])
            offset += len(f)
    assert offset == len(grip), f"{root}: {offset} video frames but {len(grip)} data rows"
    index = np.concatenate(index)
    return (
        np.concatenate(cubes),
        np.concatenate(clear),
        np.concatenate(hands),
        grip[index],
        index / FPS,
    )


def tower_height(cubes, clear, mark):
    """Per frame: number of stacked cubes the image proves, and the most that can still stand (cubes seen elsewhere).

    A higher cube is closer to the camera, so it appears further up in the image: about 9 rows per level.
    A cube with another one on it is partly hidden: bare cubes show about 300 pixels, covered ones less than 260.
    """
    x, y, size, jaw = cubes[..., 0] - mark[0], cubes[..., 1] - mark[1], cubes[..., 2], cubes[..., 3]
    free = (
        (np.abs(x) < 17) & (size > 200) & (jaw < 15)
    )  # at the marked spot, fully visible, no gripper beside it
    on = lambda a, b, lo, hi: (
        (size[:, b] > 25)
        & (size[:, b] < 260)
        & (np.abs(x[:, a] - x[:, b]) < 13)
        & (y[:, b] - y[:, a] >= lo)
        & (y[:, b] - y[:, a] <= hi)
    )
    between = lambda k, lo, hi: (y[:, k] >= lo) & (y[:, k] <= hi)
    bare = size > 265
    red = free[:, 0] & bare[:, 0] & between(0, -14, 11)
    yellow = (
        free[:, 1]
        & bare[:, 1]
        & (on(1, 0, 5, 20) & between(1, -26, 4) | (size[:, 0] <= 25) & between(1, -17, -6))
    )
    green = (
        free[:, 2]
        & ~bare[:, 1]
        & (
            (on(2, 1, 5, 23) | on(2, 0, 14, 37)) & between(2, -36, -2)
            | (size[:, 0] + size[:, 1] < 260) & between(2, -34, -17)
        )
    )
    near = (np.abs(x) < 22) & (y > -42) & (y < 26) & (size > 40)
    # A cube hidden by the arm is still where it was last seen. So green on red is no tower while yellow lies elsewhere.
    elsewhere = np.zeros((len(x), 3), bool)
    for k in range(3):
        seen = np.where(near[:, k] | (size[:, k] > 100), np.arange(len(x)), -1)
        last = np.maximum.accumulate(seen)
        elsewhere[:, k] = (last >= 0) & ~near[last, k]
    yellow &= ~elsewhere[:, 0]
    green &= ~elsewhere[:, 0] & ~elsewhere[:, 1]
    proven = np.full(len(x), -1)
    for k, placed in enumerate((red, yellow, green)):
        proven[placed] = k + 1  # the highest one wins
    proven[clear & ~near.any(1)] = 0
    limit = np.full(len(x), 3)
    for k in (2, 1, 0):
        limit[(size[:, k] > 100) & ~near[:, k]] = k
    k = bare[:, 0]
    limit[k] = np.minimum(limit[k], np.where(np.abs(x[k, 0]) < 17, 1, 0))
    limit[on(2, 1, 5, 23) & (size[:, 2] > 200)] = (
        3  # pushed aside but still a tower: not knocked over yet
    )
    return proven, limit


def label(cubes, clear, hands, grip, t, mark, timeout):
    proven, limit = tower_height(cubes, clear, mark)
    # A hand counts as present from 0.5 s before to 0.5 s after it is seen. Meanwhile the picture proves nothing.
    pad = round(0.5 * HZ)
    hands = (
        np.convolve(hands, np.ones(2 * pad + 1), "same")[: len(t)] > 0
        if len(t) > 2 * pad
        else np.asarray(hands, bool)
    )
    proven[hands], limit[hands] = -1, 3
    n = 3  # evidence must last 0.3 s
    for i in range(len(t) - 1, -1, -1):
        w = slice(max(i - n + 1, 0), i + 1)
        if not (proven[w] == proven[i]).all():
            proven[i] = -1
        limit[i] = limit[w].max()
    limit = np.where(proven >= 0, np.minimum(limit, proven), limit)
    closing = np.zeros(len(t), bool)  # the gripper closes after it was open
    was_open = False
    for i, g in enumerate(grip):
        if g > OPEN:
            was_open = True
        elif g < CLOSED and was_open:
            closing[i], was_open = True, False

    rows, level, start, helped = (
        [],
        0,
        0,
        False,
    )  # level = number of cubes stacked = index of the current subtask

    def close(i, outcome, seen=True):
        nonlocal start
        rows.append(
            dict(
                subtask=SUBTASKS[level],
                start=round(float(t[start]), 1),
                end=round(float(t[i]), 1),
                seconds=round(float(t[i] - t[start]), 1) if seen else None,
                outcome=outcome,
                grasps=int(closing[start:i].sum()) if seen and level < 3 else None,
                helped=helped,
            )
        )
        start = i

    i = 0
    while i < len(t):
        if hands[i]:  # go on with whatever stands there when the hand is gone
            close(i, "hand")
            while i < len(t) and (hands[i] or proven[i] < 0 < limit[i]):
                i += 1
            if i == len(t):
                return rows
            level, start = max(int(proven[i]), 0), i
            helped = level > 0
            continue
        if level == 0:
            helped = False
        if limit[i] < level:
            j = min(i + round(1.5 * HZ), len(t) - 1)  # let the cubes come to rest
            left = int(limit[i : j + 1].min())
            close(
                i, "success" if level == 3 and left < 2 else "collapse"
            )  # only green came off: not knocked over
            level, i = left, j
            continue
        if proven[i] > level:
            several = (
                proven[i] - level > 1
            )  # the arm hid a step in between: placed, but when is unknown
            while level < proven[i]:
                close(i, "success", seen=not several)
                level += 1
        if t[i] - t[start] > timeout:
            close(i, "timeout")
        i += 1
    if start < len(t) - 1:
        close(len(t) - 1, "unfinished")
    return rows


def summarize(rows, minutes):
    s = {
        "minutes": round(minutes, 1),
        "towers": sum(
            r["subtask"] == "place green" and r["outcome"] == "success" and not r["helped"]
            for r in rows
        ),
    }
    s["hands"] = sum(r["outcome"] == "hand" for r in rows)
    knocks = [r["end"] for r in rows if r["subtask"] == "knock over" and r["outcome"] == "success"]
    s["full loops"] = len(knocks)
    s["median seconds per loop"] = (
        round(float(np.median(np.diff(knocks))), 1) if len(knocks) > 1 else None
    )
    for name in SUBTASKS:
        done = [
            r for r in rows if r["subtask"] == name and r["outcome"] not in ("unfinished", "hand")
        ]
        good = [r for r in done if r["outcome"] == "success"]
        s[name] = {
            "success": len(good),
            "total": len(done),
            "collapse": sum(r["outcome"] == "collapse" for r in done),
            "timeout": sum(r["outcome"] == "timeout" for r in done),
            "median seconds": round(
                float(np.median([r["seconds"] for r in good if r["seconds"]])), 1
            )
            if any(r["seconds"] for r in good)
            else None,
            "first grasp": sum(r["grasps"] == 1 for r in good) if name != "knock over" else None,
        }
    return s


def draw(root, rows, out):
    import cv2

    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "640x480",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out,
        ],
        stdin=subprocess.PIPE,
    )
    colors = {
        "success": (80, 170, 40),
        "collapse": (40, 40, 220),
        "timeout": (0, 140, 255),
        "hand": (200, 60, 160),
        "unfinished": (120, 120, 120),
    }
    n, k = 0, 0
    for video in sorted((root / "videos/observation.images.overhead").rglob("*.mp4")):
        dec = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                video,
                "-vf",
                "scale=640:480",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            stdout=subprocess.PIPE,
        ).stdout
        while raw := dec.read(640 * 480 * 3):
            n += 1
            if n % 4:
                continue
            now = n / FPS
            while k < len(rows) - 1 and now > rows[k]["end"]:
                k += 1
            f = np.frombuffer(raw, np.uint8).reshape(480, 640, 3).copy()
            cv2.rectangle(f, (0, 0), (640, 26), (30, 30, 30), -1)
            cv2.putText(
                f,
                f"{now:6.1f}s  {rows[k]['subtask']}",
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            last = rows[k - 1] if k else None
            if last and now - last["end"] < 4:
                cv2.rectangle(f, (330, 0), (640, 26), colors[last["outcome"]], -1)
                cv2.putText(
                    f,
                    f"{last['subtask']}: {last['outcome']}",
                    (338, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            enc.stdin.write(f.tobytes())
    enc.stdin.close()
    enc.wait()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("datasets", nargs="+", type=Path)
    p.add_argument("--video", action="store_true")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument(
        "--mark",
        type=float,
        nargs=2,
        default=(158, 118),
        help="where the red cube belongs, in a 320x240 image",
    )
    a = p.parse_args()
    cell = lambda x: f"{x['success']}/{x['total']}"
    print(
        f"{'recording':44s} {'min':>5s} {'towers':>6s} {'s/loop':>6s} "
        + " ".join(f"{s:>12s}" for s in SUBTASKS)
        + "  collapse timeout hands"
    )
    for root in a.datasets:
        cubes, clear, hands, grip, t = track(root, a.mark)
        rows = label(cubes, clear, hands, grip, t, a.mark, a.timeout)
        s = summarize(rows, t[-1] / 60)
        (root / "eval").mkdir(exist_ok=True)
        with open(root / "eval/subtasks.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        (root / "eval/summary.json").write_text(json.dumps(s, indent=2))
        print(
            f"{root.name:44s} {s['minutes']:5.1f} {s['towers']:6d} {s['median seconds per loop'] or '-':>6} "
            + " ".join(f"{cell(s[x]):>12s}" for x in SUBTASKS)
            + f"  {sum(s[x]['collapse'] for x in SUBTASKS):8d} {sum(s[x]['timeout'] for x in SUBTASKS):7d} {s['hands']:5d}",
            flush=True,
        )
        if a.video:
            draw(root, rows, root / "eval/labels.mp4")


if __name__ == "__main__":
    main()
