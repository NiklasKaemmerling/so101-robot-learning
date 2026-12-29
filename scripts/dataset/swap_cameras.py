"""Swap two camera keys in a recorded session dataset (cameras were plugged in the other way round).

Swaps everything that belongs to a camera, so the dataset is as if recorded with the right names:
- videos/observation.images.<a> <-> <b>
- meta/stats.json and the per-episode stats in meta/episodes (image statistics)
- raw.timestamps: the <a>.* and <b>.* timing values (data parquet + their stats)
- raw/*_camera_frames.parquet (camera column) and raw/episodes.jsonl (per-camera counts)

A full copy is kept in data/<task>/backups/<session>.bak_<timestamp> first.

Usage:
    uv run python scripts/dataset/swap_cameras.py \
        data/stack_cubes/sessions/25122026/stack_cubes_s005
    uv run python scripts/dataset/swap_cameras.py <dataset> --cams overhead wrist
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def swap_list(values: list, idx_a: list[int], idx_b: list[int]) -> list:
    out = list(values)
    for i, j in zip(idx_a, idx_b, strict=True):
        out[i], out[j] = values[j], values[i]
    return out


def rewrite_parquet(path: Path, fn) -> None:
    table = pq.read_table(path)
    new = fn(table)
    pq.write_table(new.replace_schema_metadata(table.schema.metadata), path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("dataset", type=Path)
    p.add_argument("--cams", nargs=2, default=["overhead", "wrist"])
    args = p.parse_args()
    root: Path = args.dataset.resolve()
    a, b = args.cams
    ka, kb = f"observation.images.{a}", f"observation.images.{b}"

    info = json.loads((root / "meta" / "info.json").read_text())
    if ka not in info["features"] or kb not in info["features"]:
        raise SystemExit(f"{root}: features {ka} / {kb} not found")

    stamp = f"{root.name}.bak_{datetime.now():%Y%m%d_%H%M%S}"
    # data/<task>/sessions/[<day>/]<s> -> data/<task>/backups/<s>.bak_*: collect.py never sees it
    sessions = next((p for p in root.parents if p.name == "sessions"), None)
    backup_dir = sessions.parent / "backups" if sessions else root.parent
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / stamp
    shutil.copytree(root, backup)
    print(f"Backup: {backup}")

    # timing columns of the two cameras inside raw.timestamps
    names = info["features"].get("raw.timestamps", {}).get("names", [])
    idx_a = [i for i, n in enumerate(names) if n.startswith(f"{a}.")]
    idx_b = [names.index(f"{b}." + names[i].split(".", 1)[1]) for i in idx_a]

    # 1. videos
    va, vb, tmp = root / "videos" / ka, root / "videos" / kb, root / "videos" / "_swap_tmp"
    va.rename(tmp)
    vb.rename(va)
    tmp.rename(vb)
    print("  videos swapped")

    # 2. global stats
    stats_path = root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    stats[ka], stats[kb] = stats[kb], stats[ka]
    if idx_a and "raw.timestamps" in stats:
        for k, v in stats["raw.timestamps"].items():
            if isinstance(v, list) and len(v) == len(names):
                stats["raw.timestamps"][k] = swap_list(v, idx_a, idx_b)
    stats_path.write_text(json.dumps(stats, indent=4))
    print("  meta/stats.json swapped")

    # 3. per-episode metadata: columns of a <-> b, raw.timestamps stats element-wise
    def fix_episodes(t: pa.Table) -> pa.Table:
        cols = {n: t.column(n) for n in t.column_names}
        for n in t.column_names:
            for pre_x, pre_y in ((f"/{ka}/", f"/{kb}/"),):
                if pre_x in n:
                    other = n.replace(pre_x, pre_y)
                    cols[n], cols[other] = t.column(other), t.column(n)
            if idx_a and n.startswith("stats/raw.timestamps/"):
                vals = t.column(n).to_pylist()
                if vals and isinstance(vals[0], list) and len(vals[0]) == len(names):
                    fixed = [swap_list(v, idx_a, idx_b) for v in vals]
                    cols[n] = pa.chunked_array([pa.array(fixed, type=t.column(n).type)])
        return pa.table([cols[n] for n in t.column_names], schema=t.schema)

    for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        rewrite_parquet(f, fix_episodes)
    print("  meta/episodes swapped")

    # 4. raw.timestamps values in the frame data
    def fix_data(t: pa.Table) -> pa.Table:
        if not idx_a or "raw.timestamps" not in t.column_names:
            return t
        col = t.column("raw.timestamps")
        fixed = [swap_list(v, idx_a, idx_b) for v in col.to_pylist()]
        i = t.column_names.index("raw.timestamps")
        return t.set_column(i, t.schema.field(i), pa.array(fixed, type=col.type))

    for f in sorted((root / "data").rglob("*.parquet")):
        rewrite_parquet(f, fix_data)
    print("  raw.timestamps swapped")

    # 5. raw sidecar files
    for f in sorted((root / "raw").glob("*_camera_frames.parquet")):

        def fix_frames(t: pa.Table) -> pa.Table:
            cams = [b if c == a else a if c == b else c for c in t.column("camera").to_pylist()]
            i = t.column_names.index("camera")
            return t.set_column(i, t.schema.field(i), pa.array(cams, type=pa.string()))

        rewrite_parquet(f, fix_frames)
    log = root / "raw" / "episodes.jsonl"
    if log.exists():
        lines = []
        for line in log.read_text().splitlines():
            e = json.loads(line)
            for key in ("camera_frames_delivered", "camera_frames_used"):
                if key in e and a in e[key] and b in e[key]:
                    e[key][a], e[key][b] = e[key][b], e[key][a]
            lines.append(json.dumps(e))
        log.write_text("\n".join(lines) + "\n")
    print("  raw/ swapped")
    (root / "raw" / "cameras_swapped.json").write_text(
        json.dumps({"swapped": [a, b], "at": datetime.now().isoformat(timespec="seconds")})
    )
    print("Done.")


if __name__ == "__main__":
    main()
