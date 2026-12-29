"""Record a LeRobotDataset session and keep every raw (arrival) timestamp.

``lerobot-record`` stores ``timestamp = frame_index / fps``: an ideal grid. The real moments at
which servo positions and camera frames arrived are thrown away. This recorder runs the same
teleoperation loop and writes a standard LeRobotDataset v3.0 (trainable as usual), plus:

Per frame, as extra dataset columns (prefix ``raw.``, which policies ignore):

- ``raw.timestamps`` (float64): seconds since the episode anchor, on CLOCK_MONOTONIC
  (``time.perf_counter`` on Linux), of tick_start, follower_read_start/_end,
  leader_read_start/_end, send_start/_end, and per camera
  ``<cam>.kernel`` (V4L2 buffer timestamp set by the driver when the frame arrived),
  ``<cam>.dequeue`` (frame handed to user space), ``<cam>.ready`` (decoded) and ``<cam>.seq``
  (running frame number: repeated or skipped camera frames show up here).
- ``raw.action_sent`` (float32): the goal actually written to the servos after the
  ``max_relative_target`` clamp. ``action`` stays the leader position, as in lerobot-record.

Per episode, in ``<dataset>/raw/`` (not carried into merged datasets):

- ``episode_NNNNNN_camera_frames.parquet``: every frame each camera delivered, also the ones no
  tick used, with kernel/dequeue/ready times and the frame_index that used it (-1 if none).
- ``episodes.jsonl``: the episode anchor (``monotonic_s``, float64) with the wall clock read at the
  same moment (``wall_time_ns``), plus loop statistics. Absolute monotonic time = anchor + value,
  UTC in ns = wall_time_ns + value * 1e9. Times are stored relative to the anchor so they keep
  microsecond resolution even where a loader casts them to float32 (LeRobotDataset does).

The dataset is written in a separate process (dataset_process.py): saving an episode or segment
takes 1-2 s and must not pause the control loop.

Called by ``collect.py record``; not meant to be run directly.
"""

from __future__ import annotations

import contextlib
import logging
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from dataset_process import DatasetProcess
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.utils import log_say

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware"))
from record_teleop import read_follower_block

LOOP_TIMES = [
    "tick_start",
    "follower_read_start",
    "follower_read_end",
    "leader_read_start",
    "leader_read_end",
    "send_start",
    "send_end",
]
CAM_TIMES = ["kernel", "dequeue", "ready", "seq"]


class TimestampedOpenCVCamera(OpenCVCamera):
    """OpenCVCamera that keeps the arrival timing of every frame it reads.

    ``grab()`` returns when the driver hands over a buffer (dequeue); ``CAP_PROP_POS_MSEC`` then
    holds the V4L2 buffer timestamp the driver set on arrival; ``retrieve()`` decodes the MJPEG.
    """

    def __init__(self, config: OpenCVCameraConfig):
        super().__init__(config)
        self._seq = 0
        self._pending: tuple[float, float] = (math.nan, math.nan)
        self.latest_meta: tuple[int, float, float, float] | None = None
        self._events: list[tuple[int, float, float, float]] = []
        self._events_lock = threading.Lock()

    def _read_from_hardware(self) -> np.ndarray:
        cap = self.videocapture
        if cap is None:
            raise DeviceNotConnectedError(f"{self} videocapture is not initialized")
        if not cap.grab():
            raise RuntimeError(f"{self} grab failed")
        t_dequeue = time.perf_counter()
        t_kernel = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ok, frame = cap.retrieve()
        if not ok:
            raise RuntimeError(f"{self} retrieve failed")
        self._pending = (t_kernel if t_kernel > 0 else math.nan, t_dequeue)
        return frame

    def _read_loop(self) -> None:  # same as OpenCVCamera._read_loop, plus the frame's timing
        stop_event = self.stop_event
        if stop_event is None:
            raise RuntimeError(f"{self}: stop_event is not initialized before starting read loop.")
        failures = 0
        while not stop_event.is_set():
            try:
                raw = self._read_from_hardware()
                frame = self._postprocess_image(raw)
                t_ready = time.perf_counter()
                t_kernel, t_dequeue = self._pending
                self._seq += 1
                meta = (self._seq, t_kernel, t_dequeue, t_ready)
                with self.frame_lock:
                    self.latest_frame = frame
                    self.latest_timestamp = t_ready
                    self.latest_meta = meta
                with self._events_lock:
                    self._events.append(meta)
                self.new_frame_event.set()
                failures = 0
            except DeviceNotConnectedError:
                break
            except Exception as e:
                failures += 1
                if failures > 10:
                    raise RuntimeError(f"{self} exceeded maximum consecutive read failures.") from e
                logging.warning(f"Error reading frame in background thread for {self}: {e}")

    def read_latest_with_meta(self, max_age_ms: float = 500):
        with self.frame_lock:
            frame, meta = self.latest_frame, self.latest_meta
        if frame is None or meta is None:
            raise RuntimeError(f"{self} has not captured any frame yet")
        age_ms = (time.perf_counter() - meta[3]) * 1e3
        if age_ms > max_age_ms:
            # e.g. right after a blocking save/discard: wait for the next frame instead of failing
            self.new_frame_event.clear()
            if not self.new_frame_event.wait(timeout=1.0):
                raise TimeoutError(f"{self} no new frame for {age_ms + 1000:.0f} ms")
            with self.frame_lock:
                frame, meta = self.latest_frame, self.latest_meta
        return frame, meta

    def drain_events(self) -> list[tuple[int, float, float, float]]:
        with self._events_lock:
            events, self._events = self._events, []
        return events


@dataclass
class EpisodeStats:
    frames: int = 0
    overruns: int = 0
    read_errors: int = 0  # ticks skipped because a servo read failed
    dropped: int = 0  # ticks not stored because the dataset writer fell behind (buffer full)
    work_ms: list[float] = field(default_factory=list)


def make_hardware(robot_cfg: dict):
    f = {k: v for k, v in robot_cfg["follower"].items() if k != "type"}
    max_rel = f.pop("max_relative_target", None)
    follower = SOFollower(SOFollowerRobotConfig(**f, max_relative_target=None))  # clamped here
    leader_cfg = {k: v for k, v in robot_cfg["leader"].items() if k != "type"}
    leader = SOLeader(SOLeaderTeleopConfig(**leader_cfg))
    cameras = {
        name: TimestampedOpenCVCamera(
            OpenCVCameraConfig(
                index_or_path=Path(c["index_or_path"]),
                width=c.get("width"),
                height=c.get("height"),
                fps=c.get("fps"),
                fourcc=c.get("fourcc"),
            )
        )
        for name, c in (robot_cfg.get("cameras") or {}).items()
    }
    return follower, leader, cameras, max_rel


def dataset_features(motors: list[str], cameras: dict, robot_cfg: dict) -> dict:
    names = [f"{m}.pos" for m in motors]
    feats = {
        "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
        "action": {"dtype": "float32", "shape": (len(names),), "names": names},
        "raw.action_sent": {"dtype": "float32", "shape": (len(names),), "names": names},
    }
    for name in cameras:
        c = robot_cfg["cameras"][name]
        feats[f"observation.images.{name}"] = {
            "dtype": "video",
            "shape": (c["height"], c["width"], 3),
            "names": ["height", "width", "channels"],
            "info": {"is_depth_map": False},
        }
    timing = LOOP_TIMES + [f"{cam}.{t}" for cam in cameras for t in CAM_TIMES]
    feats["raw.timestamps"] = {"dtype": "float64", "shape": (len(timing),), "names": timing}
    return feats


def clamp(goal: dict, present: dict, max_rel) -> dict:
    if max_rel is None:
        return dict(goal)
    out = {}
    for key, g in goal.items():
        cap = max_rel[key.removesuffix(".pos")] if isinstance(max_rel, dict) else max_rel
        p = present[key]
        out[key] = p + max(-cap, min(cap, g - p))
    return out


def viewer_reachable(display_cfg: dict) -> bool:
    """A rerun viewer that is not running makes the SDK buffer frames and block the loop."""
    import socket

    ip, port = display_cfg.get("ip"), display_cfg.get("port")
    if not ip:
        return True  # local viewer spawned by rerun itself
    try:
        with socket.create_connection((ip, int(port or 9876)), timeout=1.0):
            return True
    except OSError:
        return False


def record_session(
    robot_cfg: dict,
    task: dict,
    root: Path,
    repo_id: str,
    num_episodes: int | None = None,
    resume: bool = False,
    plan: list[str] | None = None,
    plan_offset: int = 0,
    info: dict | None = None,
    confirm_start: bool = True,
) -> dict:
    """Record episodes back to back into ``root`` until stopped. Returns a summary for the log.

    Continuous loop: an episode ends with → / n (saved, the next one starts right away), or when
    ``task["episode_time_s"]`` runs out (a safety cap; null = no cap). ← / r discards the running
    episode and starts it again; Esc / q discards the running episode and ends the session.
    ``task["reset_time_s"]`` > 0 inserts an unrecorded reset between episodes.

    Continuous mode (``task["segment_s"]`` set): no episode boundaries for the operator. The
    recording is cut automatically into segments of segment_s seconds, each saved as one dataset
    episode as soon as it is full (a crash loses at most one segment). Esc / q saves the running
    segment and ends the session; ← / r discards the running segment.

    num_episodes: optional limit; None = until Esc / q.
    plan: scene variations, cycled; episode i of this session gets plan[(plan_offset + i) % len].
    info: extra fields for the dashboard header (session name, operator, ...).
    confirm_start: connect, start the dashboard and teleoperate without recording until Enter is
        pressed. The dataset is only created after that, so aborting leaves no empty session.
    """
    rec = robot_cfg.get("recording") or {}
    fps = int(robot_cfg.get("fps", 30))
    period = 1.0 / fps
    sounds = bool(rec.get("play_sounds", False))
    display = (robot_cfg.get("display") or {}).get("enabled", False)
    if display and not viewer_reachable(robot_cfg["display"]):
        logging.warning("Rerun viewer not reachable: display disabled (it would stall the loop)")
        display = False
    plan = plan or []

    def plan_at(i: int) -> str | None:
        return plan[(plan_offset + i) % len(plan)] if plan else None

    def seconds(value) -> float:
        return float(value) if value else math.inf

    continuous = bool(task.get("segment_s"))
    unit = "segment" if continuous else "episode"
    if continuous:
        episode_s, reset_s = float(task["segment_s"]), 0
    else:
        episode_s, reset_s = seconds(task.get("episode_time_s")), task.get("reset_time_s") or 0
    min_frames = int(float(rec.get("min_episode_s", 2.0)) * fps)
    # A garbled servo reply skips one tick; only this many failures in a row abort the session.
    max_read_failures = int(
        rec.get("max_consecutive_read_failures", 15)
    )  # shorter ones are discarded

    follower, leader, cameras, max_rel = make_hardware(robot_cfg)
    leader.connect()
    follower.connect()
    writer: DatasetProcess | None = None
    listener = None
    dash = None
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    summary: dict = {"episodes": [], "stopped_early": False}
    try:
        for cam in cameras.values():
            cam.connect()
        motors = list(follower.bus.motors)
        keys = [f"{m}.pos" for m in motors]
        feats = dataset_features(motors, cameras, robot_cfg)
        retries = follower.config.num_read_retries

        if display:
            from lerobot.utils.visualization_utils import init_visualization, log_visualization_data

            d = robot_cfg["display"]
            init_visualization("rerun", session_name=repo_id, ip=d.get("ip"), port=d.get("port"))

        dash_cfg = robot_cfg.get("dashboard") or {}
        if dash_cfg.get("enabled"):
            from dashboard import Dashboard

            dash = Dashboard(
                dash_cfg.get("host", "0.0.0.0"),
                int(dash_cfg.get("port", 8001)),
                cameras,
                {n: c.get("fps") for n, c in (robot_cfg.get("cameras") or {}).items()},
                motors,
                fps,
                {"task": task["task"], "fps": fps, **(info or {})},
                root,
            )
            dash.start()
            print(f"Dashboard running: {dash_cfg.get('url_hint') or dash.url}")

        def on_saved(ep_info: dict) -> None:  # called from the writer's reply thread
            summary["episodes"].append(ep_info)
            if dash is not None:
                dash.episode_saved(ep_info)
            used, delivered = ep_info["camera_frames_used"], ep_info["camera_frames_delivered"]
            print(
                f"  {unit} {ep_info['episode_index']}: {ep_info['frames']} frames, "
                f"{ep_info['overruns']} overruns, "
                f"{ep_info['read_errors']} skipped ticks (servo read errors), "
                f"{ep_info['dropped_frames']} dropped (writer too slow), "
                f"work p95 {ep_info['work_ms_p95']} ms, "
                f"saved in the background in {ep_info['save_s']} s, camera frames used/delivered "
                + ", ".join(f"{c} {used[c]}/{delivered[c]}" for c in cameras)
            )

        # Started now, so its slow imports are done by the time Enter is pressed.
        writer = DatasetProcess(
            feats, max(1, int(float(rec.get("writer_buffer_s", 10)) * fps)), on_saved
        )

        def run_phase(
            duration_s: float,
            record: bool,
            anchor_s: float = 0.0,
            until: threading.Event | None = None,
        ) -> tuple[EpisodeStats, dict, dict]:
            stats = EpisodeStats()
            used = {cam: {} for cam in cameras}  # seq -> first frame_index that used it
            # Frames from before the phase are dropped, except each camera's newest one: the
            # first tick of the phase may still use it.
            seeds = {}
            for name, cam in cameras.items():
                cam.drain_events()
                seeds[name] = [cam.latest_meta] if cam.latest_meta else []
            start = time.perf_counter()
            deadline = start
            failures_in_row = 0
            while time.perf_counter() - start < duration_s:
                if until is not None and until.is_set():
                    break
                if events["exit_early"]:
                    events["exit_early"] = False
                    break
                t_tick = time.perf_counter()
                side = "follower"
                try:
                    t_f0 = time.perf_counter()
                    # one bus packet: position plus load/voltage/temperature/status (dashboard)
                    pos, servo = read_follower_block(follower.bus, motors, retries)
                    obs = {f"{m}.pos": pos[m] for m in motors}
                    t_f1 = time.perf_counter()
                    side = "leader"
                    t_l0 = time.perf_counter()
                    act = leader.get_action()
                    t_l1 = time.perf_counter()
                except (ConnectionError, RuntimeError) as e:
                    # Garbled/incomplete serial reply (seen in the VM under encoding load): skip
                    # this tick entirely - nothing sent, no frame stored; the gap shows in
                    # raw.timestamps. Give up only if the link stays broken.
                    failures_in_row += 1
                    stats.read_errors += 1
                    logging.warning("servo read failed (%s), tick skipped: %s", side, e)
                    if dash is not None:
                        dash.read_error(f"servo read failed ({side}): tick skipped")
                    if failures_in_row >= max_read_failures:
                        raise
                    deadline += period
                    time.sleep(max(0.0, deadline - time.perf_counter()))
                    continue
                failures_in_row = 0
                images, metas = {}, {}
                for name, cam in cameras.items():
                    images[name], metas[name] = cam.read_latest_with_meta()
                goal = clamp(act, obs, max_rel)
                t_s0 = time.perf_counter()
                follower.send_action(goal)
                t_s1 = time.perf_counter()

                if record:
                    timing = [t - anchor_s for t in (t_tick, t_f0, t_f1, t_l0, t_l1, t_s0, t_s1)]
                    for name in cameras:
                        seq, t_kernel, t_dequeue, t_ready = metas[name]
                        timing += [t_kernel - anchor_s, t_dequeue - anchor_s, t_ready - anchor_s]
                        timing.append(float(seq))
                    frame = {
                        "observation.state": np.array([obs[k] for k in keys], np.float32),
                        "action": np.array([act[k] for k in keys], np.float32),
                        "raw.action_sent": np.array([goal[k] for k in keys], np.float32),
                        "raw.timestamps": np.array(timing, np.float64),
                        "task": task["task"],
                    }
                    for name in cameras:
                        frame[f"observation.images.{name}"] = images[name]
                    if writer.add_frame(frame):
                        for name in cameras:
                            used[name].setdefault(metas[name][0], stats.frames)
                        stats.frames += 1
                    else:
                        stats.dropped += 1
                        if stats.dropped % fps == 1:
                            logging.warning("dataset writer too slow: %d dropped", stats.dropped)

                if display:
                    log_visualization_data("rerun", observation={**obs, **images}, action=act)

                work_ms = (time.perf_counter() - t_tick) * 1e3
                stats.work_ms.append(work_ms)
                deadline += period
                now = time.perf_counter()
                overrun = now > deadline
                if dash is not None:
                    dash.tick(
                        {
                            "t": t_tick,
                            "work_ms": work_ms,
                            "overrun": overrun,
                            "recording": record,
                            "leader": [act[k] for k in keys],
                            "follower": [obs[k] for k in keys],
                            "sent": [goal[k] for k in keys],
                            "servo": servo,
                            "cams": {n: {"seq": metas[n][0]} for n in cameras},
                        }
                    )
                if overrun:
                    stats.overruns += 1
                    deadline = now  # do not burst to catch up
                else:
                    time.sleep(deadline - now)
            cam_events = {}
            for name, cam in cameras.items():
                seen, merged = set(), []
                for meta in seeds[name] + cam.drain_events():
                    if meta[0] not in seen:
                        seen.add(meta[0])
                        merged.append(meta)
                cam_events[name] = merged
            return stats, cam_events, used

        # ---- ready: live teleoperation and dashboard, nothing recorded, until Enter ----------
        if confirm_start:
            go = threading.Event()

            def wait_for_enter() -> None:
                with contextlib.suppress(EOFError):
                    input(
                        "\nArms and cameras are live (teleoperation, nothing is recorded yet).\n"
                        "Check the dashboard, then press Enter to start recording (Ctrl+C aborts) "
                    )
                go.set()

            threading.Thread(target=wait_for_enter, daemon=True).start()
            if dash is not None:
                first = plan_at(0)
                dash.set_phase(
                    "ready",
                    episode=0,
                    total=num_episodes,
                    plan_item=f"set up for the first episode: {first}" if first else None,
                )
            run_phase(math.inf, record=False, until=go)

        # ---- recording ----------------------------------------------------------------------
        writer.open(
            repo_id,
            root,
            fps,
            resume,
            image_writer_threads=4 * len(cameras),
            streaming_encoding=bool(rec.get("streaming_encoding", True)),
            encoder_threads=rec.get("encoder_threads"),  # None = codec default (all cores)
        )
        run_phase(math.inf, record=False, until=writer.opened)  # keep teleoperating meanwhile
        writer.check()
        listener, events = init_keyboard_listener()  # run_phase reads this dict from now on

        recorded = 0
        while (num_episodes is None or recorded < num_episodes) and not events["stop_recording"]:
            if not continuous or recorded == 0:
                log_say(f"Recording {unit} {recorded + 1}", sounds)
            if dash is not None:
                dash.set_phase(
                    "recording",
                    episode=recorded + 1,
                    total=num_episodes,
                    duration_s=None if math.isinf(episode_s) else episode_s,
                    unit=unit,
                    plan_item=plan_at(recorded),
                    next_item=plan_at(recorded + 1),
                )
            anchor = {"wall_time_ns": time.time_ns(), "monotonic_s": time.perf_counter()}
            stats, cam_events, used = run_phase(
                episode_s, record=True, anchor_s=anchor["monotonic_s"]
            )

            if events["stop_recording"] and not continuous:
                writer.discard_episode()  # Esc / q: the running episode is unfinished
                if dash is not None:
                    dash.episode_discarded("session stopped during the episode")
                break
            # continuous: Esc / q falls through and saves the running segment below
            if events["rerecord_episode"]:
                events["rerecord_episode"] = False
                writer.discard_episode()
                log_say("Re-record episode", sounds)
                if dash is not None:
                    dash.episode_discarded("re-record requested")
            elif stats.frames < min_frames:
                writer.discard_episode()
                print(f"  {unit} discarded: only {stats.frames} frames")
                if dash is not None:
                    dash.episode_discarded(f"{unit} too short ({stats.frames} frames)")
            else:
                work = np.array(stats.work_ms)
                ep_info = {
                    **anchor,
                    "frames": stats.frames,
                    "overruns": stats.overruns,
                    "read_errors": stats.read_errors,
                    "dropped_frames": stats.dropped,
                    "work_ms_p50": round(float(np.median(work)), 2),
                    "work_ms_p95": round(float(np.percentile(work, 95)), 2),
                    "work_ms_max": round(float(work.max()), 2),
                    "camera_frames_delivered": {c: len(e) for c, e in cam_events.items()},
                    "camera_frames_used": {c: len(u) for c, u in used.items()},
                }
                writer.save_episode(ep_info, cam_events, used)  # returns immediately
                recorded += 1

            if events["stop_recording"] or (num_episodes is not None and recorded >= num_episodes):
                break
            if not reset_s:
                continue  # continuous: the next episode starts right away
            log_say("Reset the environment", sounds)
            if dash is not None:
                nxt = plan_at(recorded)
                dash.set_phase(
                    "reset",
                    episode=recorded + 1,
                    total=num_episodes,
                    duration_s=reset_s,
                    plan_item=f"set up for the next episode: {nxt}" if nxt else None,
                )
            run_phase(reset_s, record=False)
        if dash is not None:
            dash.set_phase("saving", episode=recorded, total=num_episodes)
        writer.close()
        writer.check()
        summary["recorded"] = recorded
        if dash is not None:
            dash.set_phase("done", episode=recorded, total=num_episodes)
    finally:
        if writer is not None:
            writer.close()  # idempotent; finishes queued saves, writes the parquet footers
        if dash is not None:
            dash.stop()
        if listener is not None:
            listener.stop()
        for cam in cameras.values():
            if cam.is_connected:
                cam.disconnect()
        follower.disconnect()
        leader.disconnect()
        if display:
            from lerobot.utils.visualization_utils import shutdown_visualization

            shutdown_visualization("rerun")
    return summary
