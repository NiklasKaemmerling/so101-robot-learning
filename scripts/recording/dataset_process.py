"""Write the LeRobotDataset in its own process, so that saving never pauses teleoperation.

Saving an episode (flushing the video encoders, statistics, parquet, appending to the MP4 files)
takes 1-2 s and grows with the session. In the control loop that is a freeze of the follower at
every segment boundary; in a thread it would still compete for the GIL. Here the control loop only
copies each frame into a shared-memory ring buffer and goes on. The writer process works through
the frames and save/discard commands strictly in order; while it saves, frames wait in the buffer.

Used by record_session.py.
"""

from __future__ import annotations

import contextlib
import json
import logging
import multiprocessing as mp
import os
import queue
import signal
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np

NICE = 5  # the control loop wins when the encoders use all cores


def write_camera_events(
    root: Path, episode_index: int, events: dict, used: dict, anchor_s: float
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = {k: [] for k in ("camera", "seq", "t_kernel", "t_dequeue", "t_ready", "frame_index")}
    for cam, evs in events.items():
        for seq, t_kernel, t_dequeue, t_ready in evs:
            cols["camera"].append(cam)
            cols["seq"].append(seq)
            cols["t_kernel"].append(t_kernel - anchor_s)  # seconds since the episode anchor
            cols["t_dequeue"].append(t_dequeue - anchor_s)
            cols["t_ready"].append(t_ready - anchor_s)
            cols["frame_index"].append(used[cam].get(seq, -1))
    table = pa.table(cols)
    table = table.append_column("episode_index", pa.array([episode_index] * len(table), pa.int64()))
    out = root / "raw" / f"episode_{episode_index:06d}_camera_frames.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)


def _views(buffer, shapes: dict[str, tuple], slots: int) -> dict[str, np.ndarray]:
    """One uint8 array (slots, *shape) per image key, all backed by the shared buffer."""
    out, offset = {}, 0
    for key, shape in shapes.items():
        size = slots * int(np.prod(shape))
        out[key] = np.frombuffer(buffer, np.uint8, size, offset).reshape(slots, *shape)
        offset += size
    return out


def _open_dataset(repo_id: str, root: Path, fps: int, features: dict, resume: bool, options: dict):
    from lerobot.datasets import LeRobotDataset

    # Wait for the encoder instead of dropping video frames: the ring buffer absorbs the delay.
    options = {**options, "encoder_drop_on_full": False}
    if not resume:
        return LeRobotDataset.create(
            repo_id,
            fps,
            features,
            root=root,
            robot_type="so101_follower",
            use_videos=True,
            **options,
        )
    dataset = LeRobotDataset.resume(repo_id, root=root, **options)
    names = dataset.features.get("raw.timestamps", {}).get("names")
    if names != features["raw.timestamps"]["names"]:
        raise RuntimeError("Session was recorded with other cameras/timing columns")
    return dataset


def _writer_main(commands, replies, free_slots, buffer, shapes: dict, slots: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C: the recorder closes us in order
    os.nice(NICE)
    dataset = None
    root = None
    try:
        import lerobot.datasets  # noqa: F401  slow import, done before recording starts

        images = _views(buffer, shapes, slots)
        while True:
            try:
                cmd, *args = commands.get(timeout=1.0)
            except queue.Empty:
                if not mp.parent_process().is_alive():
                    break  # recorder crashed: keep what is saved, close the files properly
                continue
            if cmd == "frame":
                slot, frame = args
                dataset.add_frame({**frame, **{key: images[key][slot] for key in shapes}})
                free_slots.release()  # add_frame copied the images
            elif cmd == "save":
                info, cam_events, used = args
                t0 = time.perf_counter()
                index = dataset.meta.total_episodes
                dataset.save_episode()
                write_camera_events(root, index, cam_events, used, info["monotonic_s"])
                info = {
                    "episode_index": index,
                    **info,
                    "save_s": round(time.perf_counter() - t0, 2),
                }
                with (root / "raw" / "episodes.jsonl").open("a") as fh:
                    fh.write(json.dumps(info) + "\n")
                replies.put(("saved", info))
            elif cmd == "discard":
                dataset.clear_episode_buffer()
            elif cmd == "open":
                root = args[0]["root"]
                dataset = _open_dataset(**args[0])
                replies.put(("opened", None))
            elif cmd == "close":
                break
        if dataset is not None:
            dataset.finalize()  # writes the parquet footers
        replies.put(("closed", None))
    except BaseException:
        error = traceback.format_exc()
        if dataset is not None:
            with contextlib.suppress(Exception):
                dataset.finalize()  # keep the episodes saved so far readable
        replies.put(("error", error))


class DatasetProcess:
    """Recorder-side handle. Everything except ``close`` returns immediately."""

    def __init__(self, features: dict, buffer_frames: int, on_saved: Callable[[dict], None]):
        self._shapes = {k: tuple(f["shape"]) for k, f in features.items() if f["dtype"] == "video"}
        self._features = features
        self._slots = buffer_frames
        self._next = 0
        self._on_saved = on_saved
        self._error: str | None = None
        self._closing = False
        self.opened = threading.Event()  # dataset ready, or failed: call check()
        ctx = mp.get_context("spawn")  # fork is unsafe with the camera/dashboard threads
        frame_bytes = sum(int(np.prod(s)) for s in self._shapes.values())
        buffer = ctx.RawArray("B", max(1, frame_bytes * buffer_frames))
        self._images = _views(buffer, self._shapes, buffer_frames)
        self._commands, self._replies = ctx.Queue(), ctx.Queue()
        self._free = ctx.Semaphore(buffer_frames)
        self._process = ctx.Process(
            target=_writer_main,
            args=(self._commands, self._replies, self._free, buffer, self._shapes, buffer_frames),
            name="dataset-writer",
        )
        self._process.start()
        self._reader = threading.Thread(target=self._read_replies, daemon=True)
        self._reader.start()

    def _read_replies(self) -> None:
        while True:
            exited = not self._process.is_alive()  # before get: its last reply may be queued
            try:
                kind, value = self._replies.get(timeout=0.5)
            except queue.Empty:
                if not exited:
                    continue
                kind, value = "error", f"process died (exit code {self._process.exitcode})"
            if kind == "opened":
                self.opened.set()
            elif kind == "saved":
                try:
                    self._on_saved(value)
                except Exception:
                    logging.exception("on_saved callback failed")
            else:
                if kind == "error":
                    self._error = value
                self.opened.set()
                return

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Dataset writer failed: {self._error}")

    def open(self, repo_id: str, root: Path, fps: int, resume: bool, **options) -> None:
        """Create (or resume) the dataset; ``opened`` is set when it is ready."""
        self._commands.put(
            (
                "open",
                dict(
                    repo_id=repo_id,
                    root=root,
                    fps=fps,
                    features=self._features,
                    resume=resume,
                    options=options,
                ),
            )
        )

    def add_frame(self, frame: dict) -> bool:
        """Queue one frame. False if the buffer is full: the frame is not stored."""
        self.check()
        if not self._free.acquire(block=False):
            return False
        slot = self._next
        self._next = (slot + 1) % self._slots  # slots are freed in the same order
        for key, view in self._images.items():
            view[slot] = frame[key]
        rest = {k: v for k, v in frame.items() if k not in self._images}
        self._commands.put(("frame", slot, rest))
        return True

    def save_episode(self, info: dict, cam_events: dict, used: dict) -> None:
        """Save the queued frames as one episode; ``on_saved`` gets info plus index and save_s."""
        self.check()
        self._commands.put(("save", info, cam_events, used))

    def discard_episode(self) -> None:
        self.check()
        self._commands.put(("discard",))

    def close(self) -> None:
        """Finish everything queued, close the dataset and stop the process. Idempotent."""
        if not self._closing:
            self._closing = True
            self._commands.put(("close",))
        self._reader.join()
        if self._error is not None:
            self._commands.cancel_join_thread()  # nobody reads the rest
        self._process.join()
