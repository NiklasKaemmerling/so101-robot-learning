"""Merge recording sessions into one training dataset. Each 120 s segment stays one episode.

- Cuts the last seconds of each session (not of each segment), because recording stops after a failure.
- Cuts the first second of every segment after the first one in a session. Saving the previous segment blocks the
  teleop loop for a moment, and then the robot jumps.
- Drops idle frames, where the robot does not move: over a short window around the frame, no joint
  changes by --idle-threshold or more, in both the measured state and the commanded action (degrees, gripper 0-100).
  The default of 0.2 only removes complete standstill (one encoder step is 0.088 degrees). Use 1.0 for a
  stricter filter that also removes very slow motion, or 0 to keep all frames.

Usage: python scripts/dataset/prepare_dataset.py data/<output> data/<session> [data/<session> ...] [--idle-threshold 1.0]
"""

import argparse
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERAS = ["observation.images.overhead", "observation.images.wrist"]
JOINTS = ["observation.state", "action"]


def idle_mask(joints, window, threshold):
    half = window // 2
    padded = np.pad(joints, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0)
    return (np.ptp(windows, axis=-1) < threshold).all(axis=1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument(
        "--trim-end", type=float, default=10.0, help="seconds to cut from the end of each session"
    )
    parser.add_argument(
        "--trim-start",
        type=float,
        default=1.0,
        help="seconds to cut from each later segment's start",
    )
    parser.add_argument("--idle-window", type=float, default=0.3, help="seconds")
    parser.add_argument("--idle-threshold", type=float, default=0.2)
    args = parser.parse_args()

    dst = None
    for session in args.sessions:
        src = LeRobotDataset(f"local/{session.name}", root=session)
        if dst is None:
            features = {
                k: {f: src.meta.features[k][f] for f in ("dtype", "shape", "names")}
                for k in JOINTS + CAMERAS
            }
            dst = LeRobotDataset.create(
                f"local/{args.output.name}",
                fps=src.fps,
                features=features,
                root=args.output,
                robot_type=src.meta.robot_type,
                image_writer_threads=8,
            )
        joints = np.concatenate([np.stack(src.hf_dataset[k]) for k in JOINTS], axis=1)
        session_end = len(src) - round(args.trim_end * src.fps)
        for episode in src.meta.episodes:
            start, end = (
                episode["dataset_from_index"],
                min(episode["dataset_to_index"], session_end),
            )
            if episode["episode_index"] > 0:
                start += round(args.trim_start * src.fps)
            if start >= end:
                continue
            idle = idle_mask(
                joints[start:end], round(args.idle_window * src.fps), args.idle_threshold
            )
            keep = np.arange(start, end)[~idle]
            for i in keep.tolist():
                item = src[i]
                frame = {k: item[k].numpy() for k in JOINTS}
                frame |= {
                    k: (item[k] * 255).round().byte().permute(1, 2, 0).numpy() for k in CAMERAS
                }
                dst.add_frame({**frame, "task": item["task"]})
            dst.save_episode()
            total = episode["length"]
            print(
                f"{session.name} segment {episode['episode_index']}: kept {len(keep)} of {total} frames",
                flush=True,
            )
    dst.finalize()


if __name__ == "__main__":
    main()
