"""Cut hands out of recorded sessions before training. Writes a cleaned copy, never the original.

When cubes are shuffled by hand during a continuous recording, the hand is in the images. Every
stretch with a hand on the table is cut, plus a margin on both sides. The episode is split there:
the cubes jump while the hand is cut out, and an action chunk must not run across such a jump.

    data/<task>/sessions/<day>/<task>_sNNN/   original, stays as it is
    data/<task>/cleaned/<task>_sNNN/          cleaned copy, used by ``collect.py merge`` instead
        cleaning.json                         what was cut: source episode and time of every piece

Hands are found in the overhead camera (skin colour relative to the white table, see ``hands_in`` in
check_quality.py), also where they reach in from the top left. A hand in the top right corner, where
the arm comes in, is cut only while it reaches in or out. Otherwise it is the one on the leader arm:
it moves no cubes, and cutting it would split the episode in the middle of a movement. The wrist
camera is cut at the same frames. The copy is checked for hands on the table again after writing. A
session without any needs no copy.

With ``--misgrips`` misgrips shown on purpose are cut as well. For those the closed gripper is held
still next to the cube, then it opens and grasps properly. Only the way into the wrong pose is cut,
so the policy sees the correction and not the mistake: the new episode starts with the last second
of the wrong pose. ``--cut`` removes anything else, e.g. a cube stacked in the wrong order. Give the
same options again when replacing such a copy with ``--overwrite``.

Single frames that arrived damaged from a camera are left out as well. The episode is not split
there, one missing frame is only 33 ms.

Usage:
    # show the cuts only
    uv run python scripts/dataset/clean_session.py stack_cubes -s s025 --dry-run
    uv run python scripts/dataset/clean_session.py stack_cubes  # all that need it
    # cut standstill as well
    uv run python scripts/dataset/clean_session.py stack_cubes -s s025 --still 0.5
    uv run python scripts/dataset/clean_session.py stack_cubes -s s039 --misgrips --cut 0:10.5-23
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recording"))
from check_quality import (
    CAMERAS,
    FPS,
    find_sessions,
    grasps,
    gripper_position,
    hands_in,
    lowpass,
    moving_frames,
    recording_running,
    runs,
    video_jobs,
)
from collect import load_robot, task_dir

MARGIN_S = 0.5  # cut before and after a hand
REACH_IN_S = 2.0  # a hand in the corner this close to one on the table is reaching in or out
BROKEN_ROWS = 2  # of 60: a damaged JPEG is wrong from some row on
BROKEN_DIFF = 25  # mean colour difference of such a row to both neighbouring frames
MIN_PIECE_S = 2.0  # shorter pieces between two cuts are dropped
CLOSED = 5.0  # gripper opening without a cube; a cube keeps it at 12-17
OPEN = 17.0
HOLD_S = 0.4  # closed and still for this long next to a cube: a misgrip shown on purpose
HOLD_SPEED = 2.0  # cm/s
KEEP_HOLD_S = 1.0  # what stays of it, the correction starts there
RETRY_S, RETRY_CM = 6.0, 8.0  # the grasp that corrects it follows this soon and this close
APPROACH_CM = 5.0  # the way into the wrong pose starts at least this far away
LEAD = 5  # frames the leader arm is ahead of the follower
CRF = 20  # better than the recording (30), so that encoding a second time costs little
WORKERS = 4


def decode(job: tuple, size: tuple[int, int] | None = None, keyframes: bool = False) -> Iterator:
    """Yield (frame index in the episode, RGB image) for one episode of one camera."""
    import av

    av.logging.set_level(av.logging.ERROR)  # no swscaler notes
    _, path, start, length = job
    with av.open(path) as container:
        stream = container.streams.video[0]
        if keyframes:
            stream.codec_context.skip_frame = "NONKEY"
        container.seek(int(max(0, start - 0.2) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            i = round((frame.time - start) * FPS)
            if i >= length:
                return
            if i >= 0:
                if size:
                    frame = frame.reformat(width=size[0], height=size[1])
                yield i, frame.to_ndarray(format="rgb24")


def hand_frames(job: tuple) -> np.ndarray:
    """Frames of an episode (overhead camera) with a hand on the table (row 0), in the corner (1).

    Every 2nd frame is looked at.
    """
    os.nice(10)
    seen = np.zeros((2, job[3]), bool)
    for i, img in decode(job, keyframes=True):
        seen[:, i : i + 2] = np.array(hands_in(img[..., ::-1]))[:, None]
    return seen


def hands_to_cut(seen: np.ndarray) -> np.ndarray:
    """Frames with a hand on the table, or in the corner while it reaches in or out."""
    table, corner = seen
    near = np.zeros(len(table), bool)
    reach = round(REACH_IN_S * FPS)
    for a, b in runs(table):
        near[max(0, a - reach) : b + reach] = True
    return table | (corner & near)


def broken_frames(job: tuple) -> np.ndarray:
    """Damaged frames of an episode: rows unlike both neighbours, although these look alike."""
    os.nice(10)
    broken = np.zeros(job[3], bool)
    last: list[np.ndarray] = []
    for i, img in decode(job, size=(80, 60)):
        last = [*last[-2:], img.astype(np.int16)]
        if len(last) < 3:
            continue
        before, here, after = last
        change = [
            np.abs(a - b).max(-1).mean(1)
            for a, b in ((here, before), (here, after), (before, after))
        ]
        rows = np.minimum(change[0], change[1]) - 1.5 * change[2] > BROKEN_DIFF
        broken[i - 1] = rows.sum() >= BROKEN_ROWS
    return broken


def ways_into_misgrips(state: np.ndarray, action: np.ndarray) -> list[tuple[int, int]]:
    """Frame ranges in which the gripper is brought into the wrong pose on purpose."""
    x = lowpass(gripper_position(state))
    speed = np.linalg.norm(np.gradient(x, 1 / FPS, axis=0), axis=1)
    grip = lowpass(state[:, 5:6])[:, 0]
    still: list[list[int]] = []
    for a, b in runs(speed < HOLD_SPEED):
        if still and a - still[-1][1] <= 0.3 * FPS:
            still[-1][1] = b
        elif b - a >= 0.3 * FPS:
            still.append([a, b])
    starts = [i for i, _ in grasps(state, action)]
    ways = []
    for a, b in still:
        spot = np.median(x[a:b], axis=0)
        grasp = next((i for i in starts if i >= b), None)
        if b - a < HOLD_S * FPS or np.median(grip[a:b]) > CLOSED or grasp is None:
            continue
        if grasp - b > RETRY_S * FPS or np.linalg.norm((x[grasp] - spot)[:2]) > RETRY_CM:
            continue
        # back to where the gripper started to close
        opened = np.where(grip[:a] > OPEN)[0]
        start = int(opened[-1]) if len(opened) else 0
        while start > 0 and grip[start - 1] >= grip[start]:
            start -= 1
        start = max(0, start - LEAD)
        far = np.where(np.linalg.norm(x[:a] - spot, axis=1) > APPROACH_CM)[0]
        if len(far):
            start = min(start, int(far[-1]))
            # it may have been closed long before, e.g. since the knock-over: back to the last rest
            rests = [d for c, d in still if start <= c and d <= far[-1]]
            start = max([start, *rests])
        ways.append((start, max(a, b - round(KEEP_HOLD_S * FPS))))
    return ways


def pieces_to_keep(
    hand: np.ndarray, margin: int, others: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Frame ranges of an episode that stay, each becomes an episode of the copy."""
    cut = np.zeros(len(hand), bool)
    for a, b in others:
        cut[a:b] = True
    for a, b in runs(hand):
        cut[max(0, a - margin) : b + margin] = True
    if not cut.any():
        return [(0, len(hand))]
    return [(a, b) for a, b in runs(~cut) if b - a >= MIN_PIECE_S * FPS]


def without_standstill(state: np.ndarray, min_still_s: float) -> np.ndarray:
    x = lowpass(gripper_position(state))
    speed = np.linalg.norm(np.gradient(x, 1 / FPS, axis=0), axis=1)
    return moving_frames(state, speed, min_still_s)


def load_rows(root: Path) -> pd.DataFrame:
    files = sorted((root / "data").rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files]).sort_values("index")


def write_copy(source: Path, target: Path, keep: list[tuple[int, np.ndarray]]) -> None:
    """keep: (source episode, kept frame numbers) for every episode of the copy, in order."""
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets import LeRobotDataset

    info = json.loads((source / "meta" / "info.json").read_text())
    automatic = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
    features = {k: dict(v) for k, v in info["features"].items() if k not in automatic}
    columns = [k for k, v in features.items() if v["dtype"] != "video"]
    for feature in features.values():
        feature.pop("info", None)  # encoder details, filled in again when writing
        feature["shape"] = tuple(feature["shape"])
    tasks = pd.read_parquet(source / "meta" / "tasks.parquet")
    task_text = {int(i): text for text, i in zip(tasks.index, tasks["task_index"], strict=True)}
    rows = load_rows(source)
    jobs = video_jobs(source)
    per_camera = {cam: [j for j in jobs if j[0] == cam] for cam in CAMERAS}

    dataset = LeRobotDataset.create(
        f"local/{target.name}",
        info["fps"],
        features,
        root=target,
        robot_type=info["robot_type"],
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(crf=CRF),
        streaming_encoding=True,
        encoder_drop_on_full=False,
    )
    try:
        for episode in sorted({e for e, _ in keep}):
            data = rows[rows["episode_index"] == episode]
            values = {c: np.stack(data[c].to_numpy()) for c in columns}
            task = [task_text[int(t)] for t in data["task_index"]]
            piece_of = np.full(len(data), -1)
            pieces = [frames for e, frames in keep if e == episode]
            for n, frames in enumerate(pieces):
                piece_of[frames] = n
            current, expected = -1, 0
            streams = [decode(per_camera[cam][episode]) for cam in CAMERAS]
            for images in zip(*streams, strict=True):
                i = images[0][0]
                if i != expected or any(k != i for k, _ in images):
                    raise RuntimeError(f"{source.name}: videos and data do not line up at {i}")
                expected += 1
                if piece_of[i] < 0:
                    continue
                if piece_of[i] != current and current >= 0:
                    dataset.save_episode()
                current = piece_of[i]
                frame = {c: values[c][i].astype(features[c]["dtype"], copy=False) for c in columns}
                frame |= {
                    f"observation.images.{cam}": img
                    for cam, (_, img) in zip(CAMERAS, images, strict=True)
                }
                dataset.add_frame({**frame, "task": task[i]})
            if expected != len(data):
                raise RuntimeError(f"{source.name}: {expected} images for {len(data)} rows")
            dataset.save_episode()
    finally:
        dataset.finalize()


def check_copy(source: Path, copy: Path, keep: list[tuple[int, np.ndarray]], pool) -> str | None:
    """Problem found in the copy, or None: same joint data, right lengths, no hands on the table."""
    old, new = load_rows(source), load_rows(copy)
    if new["episode_index"].nunique() != len(keep):
        return "wrong number of episodes"
    for n, (episode, frames) in enumerate(keep):
        a = old[old["episode_index"] == episode].iloc[frames]
        b = new[new["episode_index"] == n]
        for c in ("observation.state", "action", "raw.timestamps"):
            if len(a) != len(b) or not np.array_equal(np.stack(a[c]), np.stack(b[c])):
                return f"{c} of episode {n} differs from the original"
    jobs = [j for j in video_jobs(copy) if j[0] == "overhead"]
    left = sum(int(h[0].sum()) for h in pool.map(hand_frames, jobs))
    return f"hands still on the table in {left} frames" if left else None


def clean(name: str, source: Path, out: Path, args: argparse.Namespace, pool) -> bool:
    jobs = video_jobs(source)
    overhead = [j for j in jobs if j[0] == "overhead"]
    checked = pool.map_async(broken_frames, jobs, chunksize=1)
    seen = pool.map(hand_frames, overhead, chunksize=1)
    broken = [np.zeros(s.shape[1], bool) for s in seen]
    for camera in CAMERAS:
        found = [b for j, b in zip(jobs, checked.get(), strict=True) if j[0] == camera]
        for episode, frames in enumerate(found):
            broken[episode] |= frames
    # a hand found in a damaged frame does not count (and was also noted for the frame after it)
    hands = [hands_to_cut(s & ~b & ~np.roll(b, 1)) for s, b in zip(seen, broken, strict=True)]
    states = load_rows(source)
    keep: list[tuple[int, np.ndarray]] = []
    log = []
    misgrips, cut_elsewhere = 0, False
    for episode, hand in enumerate(hands):
        rows = states[states["episode_index"] == episode]
        state = np.stack(rows["observation.state"])
        others = [(a, b) for e, a, b in args.cut if e == episode]
        if args.misgrips:
            action = np.stack(rows["action"])
            ways = ways_into_misgrips(state.astype(float), action.astype(float))
            misgrips += len(ways)
            others += ways
        cut_elsewhere |= bool(others)
        moving = np.ones(len(hand), bool)
        if args.still:
            moving = without_standstill(state.astype(float), args.still)
        moving &= ~broken[episode]
        for a, b in pieces_to_keep(hand, round(args.margin * FPS), others):
            frames = a + np.where(moving[a:b])[0]
            if len(frames) < MIN_PIECE_S * FPS:
                continue
            log.append(
                {
                    "episode": len(keep),
                    "source_episode": episode,
                    "from_s": round(a / FPS, 2),
                    "to_s": round(b / FPS, 2),
                    "frames": len(frames),
                }
            )
            keep.append((episode, frames))
    total = sum(len(h) for h in hands)
    kept = sum(len(f) for _, f in keep)
    visible = sum(int(h.sum()) for h in hands)
    print(
        f"{name}: hands reaching in for {visible / FPS:.1f} s, cut {(total - kept) / FPS:.1f} s of "
        f"{total / FPS / 60:.1f} min, {len(hands)} -> {len(keep)} episodes, "
        f"{sum(int(b.sum()) for b in broken)} damaged frames"
        + (f", {misgrips} misgrips on purpose" if args.misgrips else "")
    )
    for piece in log:
        print(
            f"    episode {piece['episode']}: source episode {piece['source_episode']}, "
            f"{piece['from_s']:.1f}-{piece['to_s']:.1f} s"
        )
    if args.dry_run:
        return True
    target = out / source.name
    if not visible and not args.still and not cut_elsewhere:
        if args.overwrite and (target / "cleaning.json").exists():
            shutil.rmtree(target)
            print("    nothing to cut: old copy removed, the original is used")
        else:
            print("    nothing to cut: no copy needed")
        return True
    if target.exists():
        if not args.overwrite:
            print(f"    {target} exists, use --overwrite to replace it")
            return True
        if not (target / "cleaning.json").exists():
            sys.exit(f"{target} was not written by this script, not replacing it")
    work = out / f".{source.name}.tmp"
    shutil.rmtree(work, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    write_copy(source, work, keep)
    if problem := check_copy(source, work, keep, pool):
        print(f"    FAILED, copy left in {work}: {problem}", file=sys.stderr)
        return False
    (work / "cleaning.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "source_frames": total,
                "created": datetime.now().isoformat(timespec="seconds"),
                "margin_s": args.margin,
                "still_s": args.still,
                "misgrips": misgrips if args.misgrips else None,
                "cut": [[e, round(a / FPS, 2), round(b / FPS, 2)] for e, a, b in args.cut],
                "episodes": log,
            },
            indent=2,
        )
    )
    if target.exists():
        shutil.rmtree(target)
    work.rename(target)
    print(f"    written and checked (joint data identical, no hands on the table): {target}")
    return True


def time_range(text: str) -> tuple[int, int, int]:
    """'0:10.5-23' -> episode 0, frames of 10.5 s to 23 s."""
    episode, seconds = text.split(":")
    a, b = (round(float(v) * FPS) for v in seconds.split("-"))
    if a >= b:
        raise ValueError(text)
    return int(episode), a, b


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("task", nargs="?", default="stack_cubes", choices=["stack_cubes"])
    p.add_argument("-s", "--sessions", nargs="+", default=[], help="default: all with hands")
    p.add_argument("--margin", type=float, default=MARGIN_S, help="seconds cut around a hand")
    p.add_argument("--still", type=float, metavar="S", help="also cut standstill of S seconds")
    p.add_argument("--misgrips", action="store_true", help="cut the way into deliberate misgrips")
    p.add_argument(
        "--cut",
        nargs="+",
        default=[],
        type=time_range,
        metavar="E:FROM-TO",
        help="cut these seconds of episode E too, needs one session with -s",
    )
    p.add_argument("--dry-run", action="store_true", help="only show what would be cut")
    p.add_argument("--overwrite", action="store_true", help="replace an existing cleaned copy")
    args = p.parse_args()
    if args.cut and len(args.sessions) != 1:
        p.error("--cut needs exactly one session with -s")

    if recording_running():
        sys.exit("A recording is running and CPU load disturbs the servo bus. Try again after it.")
    tdir = task_dir(load_robot(), args.task)
    roots = {n: r for n, r in find_sessions(tdir).items() if r.parent.name != "Bad"}
    wanted = [s.rsplit("_", 1)[-1] for s in args.sessions]
    if missing := set(wanted) - set(roots):
        sys.exit(f"No session with episodes: {', '.join(sorted(missing))}")
    if not wanted:
        for name in roots:
            cache = tdir / "quality" / f"{name}.json"
            result = json.loads(cache.read_text())["result"] if cache.exists() else {}
            if "hands_s" not in result:
                sys.exit(
                    f"{name} not checked yet, run first: "
                    f"scripts/dataset/check_quality.py {args.task}"
                )
            if result["hands_s"] > 0:
                wanted.append(name)
        print(f"Sessions with hands: {', '.join(wanted) or 'none'}")
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        ok = [clean(n, roots[n], tdir / "cleaned", args, pool) for n in wanted]
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
