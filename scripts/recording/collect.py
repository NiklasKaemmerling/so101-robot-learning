"""Collect LeRobot datasets in sessions: one task file, one dataset per session, merge for training.

Layout (data/ is git-ignored):

    config/robot.yaml                 hardware: ports, ids, gains, cameras
    config/tasks/<task>.yaml          task text, episode timing, scene variations
    data/<task>/sessions/<DDMMYYYY>/<task>_sNNN/
                                      one LeRobotDataset (v3.0) per recording session, written by
                                      record_session.py with all raw timestamps (raw.* columns);
                                      numbers continue across days
    data/<task>/sessions.jsonl        session log: who, when, settings, planned variations, notes
    data/<task>/merged/<task>_<date>/ all good sessions merged, the dataset you train on

Usage:
    uv run python scripts/recording/collect.py new pick_cube  # create a task file from the template
    uv run python scripts/recording/collect.py record pick_cube       # record the next session
    # add episodes to a session
    uv run python scripts/recording/collect.py record pick_cube --resume s003
    uv run python scripts/recording/collect.py status  # episodes per task and session
    # build the training dataset
    uv run python scripts/recording/collect.py merge pick_cube --exclude s002

Keys during recording: right arrow / n = episode done, left arrow / r = re-record the episode,
Esc / q = stop the session.
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import shutil
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "config"
TASKS = CONFIG / "tasks"


def load_yaml(path: Path) -> dict:
    with path.open() as fh:
        return yaml.safe_load(fh) or {}


def load_robot() -> dict:
    return load_yaml(CONFIG / "robot.yaml")


def load_task(name: str) -> dict:
    path = TASKS / f"{name}.yaml"
    if not path.exists():
        sys.exit(f"Task file {path} not found. Create it with: collect.py new {name}")
    task = load_yaml(path)
    for key in ("task",):
        if key not in task:
            sys.exit(f"{path}: missing key '{key}'")
    return task


def task_dir(robot: dict, name: str) -> Path:
    return REPO / robot.get("data_root", "data") / name


def session_dirs(tdir: Path) -> list[Path]:
    """Session datasets <task>_sNNN in sessions/<DDMMYYYY>/ (or directly in sessions/), by number.

    Anything else is ignored: zips, copies, and sessions moved to a subfolder such as
    sessions/<DDMMYYYY>/Bad/.
    """
    sdir = tdir / "sessions"
    if not sdir.exists():
        return []
    pattern = re.compile(rf"^{re.escape(tdir.name)}_s\d{{3}}$")
    days = [p for p in sdir.iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name)]
    found = [p for d in (sdir, *days) for p in d.iterdir() if p.is_dir() and pattern.match(p.name)]
    return sorted(found, key=lambda p: p.name)


def next_session_name(tdir: Path) -> str:
    """Next free number across all days, so names stay unique in the log, previews and merges.

    Also counts sorted-out sessions (Bad/) and sessions that only exist in the log.
    """
    pattern = re.compile(rf"^{re.escape(tdir.name)}_s(\d{{3}})$")
    names = [p.name for p in (tdir / "sessions").glob("**/*_s[0-9][0-9][0-9]")]
    log = tdir / "sessions.jsonl"
    if log.exists():
        names += [json.loads(x)["session"] for x in log.read_text().splitlines() if x.strip()]
    numbers = [int(m.group(1)) for n in names if (m := pattern.match(n))]
    return f"{tdir.name}_s{max(numbers, default=0) + 1:03d}"


def dataset_info(root: Path) -> dict:
    info = root / "meta" / "info.json"
    return json.loads(info.read_text()) if info.exists() else {}


def episodes_in(root: Path) -> int:
    return int(dataset_info(root).get("total_episodes", 0))


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


CAMERA_REFS = CONFIG / "camera_refs"


def _camera_feature(img):
    import cv2
    import numpy as np

    small = cv2.resize(img, (64, 48), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def check_camera_assignment(robot: dict, frames: dict) -> tuple[bool, dict]:
    """Compare frames with config/camera_refs/<name>.jpg and fix swapped paths in ``robot``.

    The fix only lives in memory, for this session: the order of the by-path devices follows the
    order in which UTM attaches the cameras. Returns (ok, frames by their corrected name).
    """
    import itertools

    import cv2

    names = list(frames)
    refs = {n: cv2.imread(str(CAMERA_REFS / f"{n}.jpg")) for n in names}
    if len(names) < 2 or any(r is None for r in refs.values()):
        print("  cameras   no reference images in config/camera_refs: assignment not checked")
        return True, frames
    feats = {n: _camera_feature(frames[n]) for n in names}
    ref_feats = {n: _camera_feature(refs[n]) for n in names}

    def total(perm) -> float:  # perm[i]: which camera name device i really is
        return sum(
            float((feats[c] * ref_feats[r]).mean()) for c, r in zip(names, perm, strict=True)
        )

    perms = sorted(itertools.permutations(names), key=total, reverse=True)
    margin = total(perms[0]) - total(perms[1])
    if margin < 0.3:
        print(
            f"  cameras   UNCLEAR which camera is which (margin {margin:.2f}): check the previews"
        )
        return False, frames
    best = perms[0]
    if tuple(best) == tuple(names):
        print(f"  cameras   match the reference images (margin {margin:.2f})")
        return True, frames
    paths = {n: robot["cameras"][n]["index_or_path"] for n in names}
    fixed_frames = {}
    for configured, actual in zip(names, best, strict=True):
        robot["cameras"][actual]["index_or_path"] = paths[configured]
        fixed_frames[actual] = frames[configured]
    print("  cameras   SWAPPED (re-attached in another order?), corrected for this session:")
    for n in names:
        print(f"              {n:<9} = {robot['cameras'][n]['index_or_path']}")
    return True, fixed_frames


def preflight(robot: dict, preview_dir: Path, session: str) -> bool:
    """Check serial ports and cameras; save one preview image per camera. True if all is fine."""
    import cv2

    ok = True
    for role in ("follower", "leader"):
        port = robot[role]["port"]
        found = Path(port).exists()
        ok &= found
        print(f"  {role:<9} {'ok     ' if found else 'MISSING'} {port}")
    frames = {}
    for name, cam in (robot.get("cameras") or {}).items():
        path = str(cam["index_or_path"])
        cap = cv2.VideoCapture(path, cv2.CAP_ANY)
        if cam.get("fourcc"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam["fourcc"]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.get("width", 640))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.get("height", 480))
        frame = None
        for _ in range(15):  # skip the first, often dark frames
            got, img = cap.read()
            frame = img if got else frame
        cap.release()
        if frame is None:
            ok = False
            print(f"  {name:<9} MISSING {path}")
        else:
            frames[name] = frame
    if not ok:
        return False
    cams_ok, frames = check_camera_assignment(robot, frames)
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        out = preview_dir / f"{session}_{name}.jpg"
        cv2.imwrite(str(out), frame)
        h, w = frame.shape[:2]
        print(f"  {name:<9} ok      {w}x{h}, brightness {frame.mean():5.1f}/255, preview {out}")
    return cams_ok


def progress_target(task: dict) -> str:
    if task.get("target_minutes"):
        return f"target {task['target_minutes']} min"
    if task.get("target_episodes"):
        return f"target {task['target_episodes']} episodes"
    return "no target set"


def cmd_new(args: argparse.Namespace) -> None:
    dst = TASKS / f"{args.name}.yaml"
    if dst.exists():
        sys.exit(f"{dst} already exists")
    shutil.copy(TASKS / "_template.yaml", dst)
    print(
        f"Created {dst}. Edit the task text and the variations, then: collect.py record {args.name}"
    )


def cmd_record(args: argparse.Namespace) -> None:
    robot, task = load_robot(), load_task(args.task)
    tdir = task_dir(robot, args.task)
    sessions = session_dirs(tdir)

    if args.resume:
        name = args.resume if args.resume.startswith(args.task) else f"{args.task}_{args.resume}"
        root = next((s for s in sessions if s.name == name), None)
        if root is None:
            sys.exit(f"Session {name} not found in {tdir / 'sessions'}")
    else:
        name = next_session_name(tdir)
        root = tdir / "sessions" / f"{datetime.now():%d%m%Y}" / name

    n = args.episodes  # None: continuous until Esc / q
    done_before = sum(episodes_in(s) for s in sessions)
    variations = task.get("variations") or []
    upcoming = (
        [variations[(done_before + i) % len(variations)] for i in range(5)] if variations else []
    )

    print(f"\nTask:     {task['task']}")
    if task.get("segment_s"):
        print(f"Session:  {name}  (continuous, saved automatically every {task['segment_s']} s)")
    else:
        cap = task.get("episode_time_s")
        limit = f"{n} episodes" if n else "until Esc / q"
        print(f"Session:  {name}  ({limit}" + (f", max {cap} s per episode)" if cap else ")"))
    print(f"Dataset:  {root}")
    fps = robot.get("fps", 30)
    done_min = sum(int(dataset_info(s).get("total_frames", 0)) for s in sessions) / fps / 60
    print(f"Progress: {done_min:.1f} min recorded ({progress_target(task)})")
    if upcoming:
        print("\nScene plan, cycled (next episodes; the dashboard always shows the current one):")
        for i, v in enumerate(upcoming, 1):
            print(f"  episode {i:2d}: {v}")
    if task.get("segment_s"):
        print("\nKeys: Esc / q = stop, saves the running segment   ← / r = discard it\n")
    else:
        print(
            "\nKeys: → / n = episode done, next starts   ← / r = redo episode\n"
            "      Esc / q = stop the session (drops the running episode)\n"
        )

    if args.dry_run:
        print(f"Dry run: would record into {root} with config/robot.yaml:")
        print(
            json.dumps(
                {k: robot.get(k) for k in ("fps", "follower", "cameras", "recording")}, indent=2
            )
        )
        return
    print("Preflight:")
    if not preflight(robot, tdir / "previews", name) and not args.force:
        sys.exit("\nPreflight failed (see above). Fix it or pass --force.")
    root.parent.mkdir(parents=True, exist_ok=True)
    print("\nCheck the previews: is every camera showing the view its name says?")
    dash = robot.get("dashboard") or {}
    if dash.get("enabled"):
        url = dash.get("url_hint") or f"port {dash.get('port')}"
        print(f"Dashboard: {url} (up as soon as arms and cameras are connected)")
    print()

    from record_session import record_session  # imports lerobot: only when recording

    started = datetime.now().isoformat(timespec="seconds")
    episodes_before = episodes_in(root)
    summary, error = {}, None
    try:
        summary = record_session(
            robot,
            task,
            root,
            f"local/{name}",
            n,
            resume=bool(args.resume),
            plan=variations,
            plan_offset=done_before,
            info={"session": name, "operator": args.operator, "note": args.note},
            confirm_start=not args.yes,
        )
    except KeyboardInterrupt:
        error = "KeyboardInterrupt"
    except Exception as e:  # still log the session, then report below
        error = repr(e)
        traceback.print_exc()
    recorded = episodes_in(root) - episodes_before

    entry = {
        "session": name,
        "started": started,
        "ended": datetime.now().isoformat(timespec="seconds"),
        "operator": args.operator,
        "episode_limit": n,
        "episodes_recorded": recorded,
        "resume": bool(args.resume),
        "error": error,
        "recorder": "scripts/recording/record_session.py (raw timestamps)",
        "episode_stats": summary.get("episodes", []),
        "task": task["task"],
        "scene_plan": [variations[(done_before + i) % len(variations)] for i in range(recorded)]
        if variations
        else [],
        "note": args.note,
        "task_notes": task.get("notes"),
        "follower": robot["follower"],
        "cameras": robot.get("cameras"),
        "git_commit": git_commit(),
    }
    tdir.mkdir(parents=True, exist_ok=True)
    with (tdir / "sessions.jsonl").open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    print(f"\n{recorded} episodes recorded in {name}. Logged to sessions.jsonl.")
    if error:
        sys.exit(f"Recording ended with an error: {error}")


def cmd_status(args: argparse.Namespace) -> None:
    robot = load_robot()
    names = [args.task] if args.task else sorted(p.stem for p in TASKS.glob("[!_]*.yaml"))
    for name in names:
        task = load_task(name)
        tdir = task_dir(robot, name)
        rows = [(s.name, dataset_info(s)) for s in session_dirs(tdir)]
        total = sum(int(i.get("total_episodes", 0)) for _, i in rows)
        frames = sum(int(i.get("total_frames", 0)) for _, i in rows)
        fps = robot.get("fps", 30)
        print(
            f"{name}: {frames / fps / 60:.1f} min, {total} episodes/segments "
            f"({progress_target(task)})  — {task['task']}"
        )
        for sname, info in rows:
            print(
                f"    {sname:<24} {info.get('total_episodes', 0):4d} episodes "
                f"{info.get('total_frames', 0) / fps / 60:6.1f} min"
            )


def training_copy(tdir: Path, session: Path) -> Path:
    """The dataset to train on for a session: the copy without hands if there is one.

    Exits if hands are visible and not cut yet (found by check_quality.py, cut by
    clean_session.py), or if the session was not checked for hands.
    """
    copy = tdir / "cleaned" / session.name
    log = copy / "cleaning.json"
    if log.exists():
        if json.loads(log.read_text())["source_frames"] == dataset_info(session)["total_frames"]:
            return copy
        sys.exit(f"{copy} is older than the session: scripts/dataset/clean_session.py --overwrite")
    cache = tdir / "quality" / f"{session.name.rsplit('_', 1)[1]}.json"
    result = json.loads(cache.read_text())["result"] if cache.exists() else {}
    if "hands_s" not in result:
        sys.exit(
            f"{session.name} not checked for hands yet: "
            f"scripts/dataset/check_quality.py {tdir.name}"
        )
    if result["hands_s"] > 0:
        sys.exit(
            f"{session.name} shows hands: run scripts/dataset/clean_session.py {tdir.name} first"
        )
    return session


def cmd_merge(args: argparse.Namespace) -> None:
    robot = load_robot()
    tdir = task_dir(robot, args.task)
    exclude = {e if e.startswith(args.task) else f"{args.task}_{e}" for e in args.exclude}
    picked = [s for s in session_dirs(tdir) if s.name not in exclude and episodes_in(s) > 0]
    if not picked:
        sys.exit("No sessions with episodes to merge")
    if args.task == "stack_cubes":  # the only task whose table check_quality.py knows
        picked = [training_copy(tdir, s) for s in picked]
    name = f"{args.task}_{datetime.now():%Y%m%d_%H%M}"
    out = tdir / "merged" / name
    cmd = [
        "uv",
        "run",
        "lerobot-edit-dataset",
        f"--new_repo_id=local/{name}",
        f"--new_root={out}",
        "--operation.type=merge",
        f"--operation.repo_ids={json.dumps([f'local/{s.name}' for s in picked])}",
        f"--operation.roots={json.dumps([str(s) for s in picked])}",
    ]
    total = sum(episodes_in(s) for s in picked)
    print(f"Merging {len(picked)} sessions ({total} episodes) into {out}")
    for s in picked:
        cleaned = "  (cleaned copy)" if s.parent.name == "cleaned" else ""
        print(f"    {s.name}: {episodes_in(s)} episodes{cleaned}")
    if args.dry_run:
        print(" \\\n  ".join(cmd))
        return
    rc = subprocess.run(cmd, cwd=REPO).returncode
    if rc == 0:
        (out / "sources.json").write_text(
            json.dumps(
                {"sessions": [s.name for s in picked], "excluded": sorted(exclude)}, indent=2
            )
        )
    sys.exit(rc)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("new", help="create config/tasks/<name>.yaml from the template")
    s.add_argument("name")
    s.set_defaults(func=cmd_new)

    s = sub.add_parser("record", help="record the next session of a task")
    s.add_argument("task")
    s.add_argument("--episodes", type=int, help="stop after N episodes (default: until Esc / q)")
    s.add_argument("--resume", metavar="SESSION", help="add episodes to a session, e.g. s003")
    s.add_argument("--note", default="", help="free text for the session log (lighting, ...)")
    s.add_argument("--operator", default=getpass.getuser())
    s.add_argument("--dry-run", action="store_true", help="show the plan and settings only")
    s.add_argument("-y", "--yes", action="store_true", help="start without confirmation")
    s.add_argument("--force", action="store_true", help="record even if the preflight fails")
    s.set_defaults(func=cmd_record)

    s = sub.add_parser("status", help="episodes per task and session")
    s.add_argument("task", nargs="?")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("merge", help="merge the sessions of a task into one training dataset")
    s.add_argument("task")
    s.add_argument("--exclude", nargs="*", default=[], help="sessions to leave out, e.g. s002")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(func=cmd_merge)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
