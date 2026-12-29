"""Live recording dashboard, served by the recorder process (record_session.py).

The recorder owns the cameras and serial ports, so the dashboard runs inside it as a small HTTP
server thread. The control loop only appends numbers to ring buffers (``Dashboard.tick``); JSON,
JPEG encoding and checks happen in the HTTP threads when a browser asks.

Open http://<vm-ip>:<port> on the Mac (port from config/robot.yaml, ``dashboard.port``).

Endpoints: /  page, /state  JSON, /stream/<camera>  MJPEG (10 fps).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

PAGE_FILE = Path(__file__).with_name("dashboard.html")
STATUS_BITS = {0: "voltage", 1: "sensor", 2: "temperature", 3: "current", 4: "angle", 5: "overload"}
STREAM_FPS = 10
CHART_STEP = 3  # send every 3rd sample of the history to the browser (10 Hz at 30 fps)

# Thresholds for the health checks (warn, bad)
LIMITS = {
    "loop_hz_ratio": (0.97, 0.9),  # of the target fps
    "work_p95_ratio": (0.85, 1.0),  # of the tick period
    "cam_fps_ratio": (0.9, 0.75),  # of the configured camera fps
    "cam_age_ms": (80, 200),
    "cam_repeat_ratio": (0.1, 0.3),  # ticks that reused the previous camera frame
    # kernel timestamp (frame start) -> frame handed to user space; includes the USB transfer of
    # one MJPEG frame, ~33 ms at 30 fps, so only clearly more than one frame time is flagged
    "cam_latency_ms": (50, 100),
    "voltage_v": (4.8, 4.5),
    "load_pct": (70, 80),  # 80 % for 2 s triggers the servo's overload protection
    "temp_c": (50, 60),
    "track_err_deg": (10, 20),  # leader vs follower, median over the last 0.5 s
    "disk_free_gb": (10, 3),
}


def level(value: float, key: str, higher_is_bad: bool = True) -> str:
    warn, bad = LIMITS[key]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "na"
    if higher_is_bad:
        return "bad" if value >= bad else "warn" if value >= warn else "ok"
    return "bad" if value <= bad else "warn" if value <= warn else "ok"


class Dashboard:
    def __init__(
        self,
        host: str,
        port: int,
        cameras: dict,
        camera_fps: dict[str, float],
        motors: list[str],
        fps: int,
        info: dict,
        dataset_root: Path,
        history_s: float = 10.0,
    ):
        self.cameras = cameras
        self.camera_fps = camera_fps
        self.motors = motors
        self.fps = fps
        self.info = {**info, "boot": time.time()}  # the page reconnects streams on change
        self.root = Path(dataset_root)
        self.lock = threading.Lock()
        n = int(history_s * fps * 1.1)
        self.hist = deque(maxlen=n)  # one dict per tick
        self.phase = {"name": "starting", "since": time.perf_counter()}
        self.episode_frames = 0
        self.episode_overruns = 0
        self.episode_read_errors = 0
        self._last_read_error_event = 0.0
        self.episodes: list[dict] = []
        self.events: deque[dict] = deque(maxlen=40)
        self._active_issues: set[str] = set()
        self._disk = {"t": 0.0, "dataset_mb": 0.0, "free_gb": float("nan")}
        self.server = ThreadingHTTPServer((host, port), self._handler())
        self.server.daemon_threads = True
        self.url = f"http://{host}:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    # ---- called by the recorder -------------------------------------------------------------
    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def set_phase(self, name: str, **info) -> None:
        with self.lock:
            self.phase = {"name": name, "since": time.perf_counter(), **info}
            if name == "recording":
                self.episode_frames = 0
                self.episode_overruns = 0
                self.episode_read_errors = 0
        self._event(
            f"phase: {name}" + (f" (episode {info['episode']})" if "episode" in info else "")
        )

    def tick(self, sample: dict) -> None:
        """sample: t, work_ms, overrun, recording, leader/follower/sent (lists), servo, cams."""
        with self.lock:
            self.hist.append(sample)
            if sample["recording"]:
                self.episode_frames += 1
                self.episode_overruns += int(sample["overrun"])

    def read_error(self, msg: str) -> None:
        with self.lock:
            self.episode_read_errors += 1
            now = time.monotonic()
            log_it = now - self._last_read_error_event > 2.0  # at most one log line per 2 s
            if log_it:
                self._last_read_error_event = now
        if log_it:
            self._event(msg, "warn")

    def episode_saved(self, info: dict) -> None:
        with self.lock:
            self.episodes.append(info)
        self._event(f"episode {info['episode_index']} saved: {info['frames']} frames")

    def episode_discarded(self, reason: str) -> None:
        self._event(f"episode discarded: {reason}")

    # ---- state for the browser --------------------------------------------------------------
    def _event(self, msg: str, lvl: str = "info") -> None:
        with self.lock:
            self.events.appendleft({"t": time.strftime("%H:%M:%S"), "msg": msg, "level": lvl})

    def _disk_usage(self) -> dict:
        now = time.monotonic()
        if now - self._disk["t"] > 5:
            size = 0
            if self.root.exists():
                for dirpath, _, files in os.walk(self.root):
                    for f in files:
                        with contextlib.suppress(OSError):
                            size += os.path.getsize(os.path.join(dirpath, f))
            probe = self.root if self.root.exists() else self.root.parent
            while not probe.exists():
                probe = probe.parent
            self._disk = {
                "t": now,
                "dataset_mb": size / 1e6,
                "free_gb": shutil.disk_usage(probe).free / 1e9,
            }
        return self._disk

    def state(self) -> dict:
        with self.lock:
            hist = list(self.hist)
            phase = dict(self.phase)
            ep_frames, ep_overruns = self.episode_frames, self.episode_overruns
            ep_read_errors = self.episode_read_errors
            episodes = list(self.episodes)
        now = time.perf_counter()
        period = 1.0 / self.fps
        issues: list[tuple[str, str]] = []  # (level, message)
        out: dict = {
            "info": self.info,
            "motors": self.motors,
            "phase": {
                **{k: v for k, v in phase.items() if k != "since"},
                "elapsed_s": now - phase["since"],
            },
            "episode": {
                "frames": ep_frames,
                "overruns": ep_overruns,
                "read_errors": ep_read_errors,
            },
            "episodes": episodes[-15:][::-1],
        }

        # loop timing over the last second and the whole history
        recent = [s for s in hist if now - s["t"] <= 1.0]
        if len(recent) >= 2:
            hz = (len(recent) - 1) / (recent[-1]["t"] - recent[0]["t"])
            work = np.array([s["work_ms"] for s in hist])
            loop = {
                "hz": hz,
                "work_p50": float(np.median(work)),
                "work_p95": float(np.percentile(work, 95)),
                "work_max": float(work.max()),
                "overruns_10s": int(sum(s["overrun"] for s in hist)),
            }
            loop["hz_level"] = level(hz / self.fps, "loop_hz_ratio", higher_is_bad=False)
            loop["work_level"] = level(loop["work_p95"] / (period * 1e3), "work_p95_ratio")
            if loop["hz_level"] != "ok":
                issues.append((loop["hz_level"], f"loop at {hz:.1f} Hz (target {self.fps})"))
            if loop["work_level"] != "ok":
                issues.append((loop["work_level"], f"loop work p95 {loop['work_p95']:.1f} ms"))
        else:
            loop = {"hz": None}
        out["loop"] = loop

        # cameras
        cams = {}
        for name, cam in self.cameras.items():
            c: dict = {}
            seqs = [s["cams"][name] for s in hist if name in s["cams"]]
            window = [s for s in hist if now - s["t"] <= 2.0 and name in s["cams"]]
            if len(window) >= 2:
                first, last = window[0]["cams"][name], window[-1]["cams"][name]
                dt = window[-1]["t"] - window[0]["t"]
                c["fps"] = (last["seq"] - first["seq"]) / dt if dt > 0 else float("nan")
                steps = np.diff([w["cams"][name]["seq"] for w in window])
                c["repeat_ratio"] = float(np.mean(steps == 0))
                c["skips"] = int(np.sum(np.maximum(steps - 1, 0)))
            meta = getattr(cam, "latest_meta", None)
            if meta:
                c["age_ms"] = (now - meta[3]) * 1e3
                c["latency_ms"] = (meta[2] - meta[1]) * 1e3 if not np.isnan(meta[1]) else None
            frame = getattr(cam, "latest_frame", None)
            if frame is not None:
                c["brightness"] = float(frame[::8, ::8].mean())
            if seqs:
                c["seq"] = seqs[-1]["seq"]
            cfps = self.camera_fps.get(name) or self.fps
            checks = [
                ("fps", c.get("fps", float("nan")) / cfps, "cam_fps_ratio", False, "fps"),
                ("age_ms", c.get("age_ms", float("nan")), "cam_age_ms", True, "frame age"),
                (
                    "repeat_ratio",
                    c.get("repeat_ratio", float("nan")),
                    "cam_repeat_ratio",
                    True,
                    "repeated frames",
                ),
                (
                    "latency_ms",
                    c.get("latency_ms") or float("nan"),
                    "cam_latency_ms",
                    True,
                    "driver latency",
                ),
            ]
            for key, val, lim, hib, label in checks:
                lv = level(val, lim, hib)
                c[f"{key}_level"] = lv
                if lv in ("warn", "bad"):
                    shown = c.get(key)
                    txt = f"{shown:.2f}" if isinstance(shown, float) else str(shown)
                    issues.append((lv, f"camera {name}: {label} {txt}"))
            cams[name] = c
        out["cameras"] = cams

        # servos (follower) and tracking
        if hist:
            last = hist[-1]
            servo = last.get("servo") or {}
            s_out: dict = {}
            if servo:
                volts = [v["voltage"] for v in servo.values()]
                s_out["voltage_min"] = min(volts)
                s_out["voltage_level"] = level(min(volts), "voltage_v", higher_is_bad=False)
                loads = {
                    m: max(abs(s["servo"][m]["load"]) for s in hist[-15:] if s.get("servo"))
                    for m in servo
                }
                s_out["load"] = loads
                s_out["load_level"] = {m: level(v, "load_pct") for m, v in loads.items()}
                s_out["temp_max"] = max(v["temp"] for v in servo.values())
                s_out["temp_level"] = level(s_out["temp_max"], "temp_c")
                errs = {
                    m: [n for b, n in STATUS_BITS.items() if int(v["status"]) >> b & 1]
                    for m, v in servo.items()
                }
                s_out["errors"] = {m: e for m, e in errs.items() if e}
                if s_out["voltage_level"] in ("warn", "bad"):
                    issues.append((s_out["voltage_level"], f"supply {s_out['voltage_min']:.1f} V"))
                for m, lv in s_out["load_level"].items():
                    if lv in ("warn", "bad"):
                        issues.append((lv, f"{m} load {loads[m]:.0f} %"))
                if s_out["temp_level"] in ("warn", "bad"):
                    issues.append(
                        (s_out["temp_level"], f"servo temperature {s_out['temp_max']} °C")
                    )
                for m, e in s_out["errors"].items():
                    issues.append(("bad", f"{m} status: {', '.join(e)}"))
            track = {}
            tail = hist[-15:]
            for i, m in enumerate(self.motors):
                if m == "gripper":
                    continue
                err = np.median([abs(s["leader"][i] - s["follower"][i]) for s in tail])
                track[m] = float(err)
                lv = level(err, "track_err_deg")
                if lv in ("warn", "bad") and phase["name"] in ("recording", "reset"):
                    issues.append((lv, f"{m}: follower {err:.1f}° behind leader"))
            s_out["track_err"] = track
            out["servo"] = s_out

            # chart data, downsampled
            pts = hist[::-1][::CHART_STEP][::-1]
            out["chart"] = {
                "t": [s["t"] - now for s in pts],
                "leader": [s["leader"] for s in pts],
                "follower": [s["follower"] for s in pts],
                "sent": [s["sent"] for s in pts],
                "load": [
                    [s["servo"][m]["load"] for m in self.motors] if s.get("servo") else None
                    for s in pts
                ],
                "period_ms": [
                    (b["t"] - a["t"]) * 1e3 for a, b in zip(hist[:-1], hist[1:], strict=True)
                ][-300:],
            }

        disk = self._disk_usage()
        out["disk"] = {k: v for k, v in disk.items() if k != "t"}
        lv = level(disk["free_gb"], "disk_free_gb", higher_is_bad=False)
        out["disk"]["level"] = lv
        if lv in ("warn", "bad"):
            issues.append((lv, f"only {disk['free_gb']:.1f} GB disk free"))

        # log an issue to the event log when it appears (key: the message without its numbers)
        current = set()
        for lv_, msg in issues:
            key = re.sub(r"[-+]?\d+(\.\d+)?", "#", msg)
            current.add(key)
            if key not in self._active_issues:
                self._event(msg, lv_)
        self._active_issues = current
        out["issues"] = [{"level": lv_, "msg": m} for lv_, m in issues]
        out["events"] = list(self.events)
        return out

    # ---- HTTP -------------------------------------------------------------------------------
    def _jpeg(self, name: str) -> bytes | None:
        cam = self.cameras.get(name)
        frame = getattr(cam, "latest_frame", None) if cam else None
        if frame is None:
            return None
        ok, buf = cv2.imencode(
            ".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70]
        )
        return buf.tobytes() if ok else None

    def _handler(self):
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send(self, code: int, ctype: str, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                path = self.path.split("?")[0]
                try:
                    if path == "/":
                        return self._send(200, "text/html; charset=utf-8", PAGE_FILE.read_bytes())
                    if path == "/state":
                        body = json.dumps(dash.state(), default=_json_default).encode()
                        return self._send(200, "application/json", body)
                    if path.startswith("/stream/"):
                        return self._stream(path.removeprefix("/stream/"))
                    return self._send(404, "text/plain", b"not found")
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _stream(self, name: str) -> None:
                if name not in dash.cameras:
                    return self._send(404, "text/plain", b"unknown camera")
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                while True:
                    jpeg = dash._jpeg(name)
                    if jpeg:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpeg)).encode()
                            + b"\r\n\r\n"
                            + jpeg
                            + b"\r\n"
                        )
                    time.sleep(1 / STREAM_FPS)

        return Handler


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and np.isnan(o):
        return None
    raise TypeError(type(o))
