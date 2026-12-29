"""Stream the cameras from config/robot.yaml to a browser (MJPEG over HTTP).

Open http://<vm-ip>:8000 on the Mac (e.g. http://192.168.64.4:8000). Every camera gets a live
view with name, resolution and measured fps. Cameras that are unplugged or busy are retried
every few seconds, so the script can keep running while you plug them in.

A V4L2 camera can be opened by one process only: stop this script before lerobot-record or
lerobot-teleoperate use the cameras.

Usage:
    uv run python scripts/hardware/stream_cameras.py
    uv run python scripts/hardware/stream_cameras.py --camera /dev/video0 --camera /dev/video2
    uv run python scripts/hardware/stream_cameras.py --port 8080 --quality 70

Endpoints: /  (all cameras), /stream/<name> (MJPEG), /snapshot/<name>.jpg, /stats (JSON)
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # no spam while retrying
RETRY_S = 3.0
BOUNDARY = "frame"


class Camera:
    """Grabs frames in a background thread and keeps the latest one as JPEG."""

    def __init__(self, name: str, cfg: dict, quality: int, overlay: bool):
        self.name = name
        self.path = cfg["index_or_path"]
        self.width = cfg.get("width", 640)
        self.height = cfg.get("height", 480)
        self.fps = cfg.get("fps", 30)
        self.fourcc = cfg.get("fourcc", "MJPG")
        self.quality = quality
        self.overlay = overlay
        self.jpeg: bytes | None = None
        self.status = "starting"
        self.measured_fps = 0.0
        self.frame_id = 0
        self.cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True, name=f"cam-{name}").start()

    def _open(self) -> cv2.VideoCapture | None:
        # same as lerobot's OpenCVCamera: let OpenCV pick the backend for a device path
        cap = cv2.VideoCapture(str(self.path), cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            return None
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame, no queued latency
        return cap

    def _publish(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self.cond:
            self.jpeg = buf.tobytes()
            self.frame_id += 1
            self.cond.notify_all()

    def _placeholder(self, text: str) -> None:
        img = np.zeros((self.height, self.width, 3), np.uint8)
        cv2.putText(
            img,
            f"{self.name}: {text}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        self._publish(img)

    def _run(self) -> None:
        while True:
            cap = self._open()
            if cap is None:
                self.status = f"cannot open {self.path} (unplugged or busy), retrying"
                self._placeholder("not available")
                time.sleep(RETRY_S)
                continue
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.status = f"streaming {w}x{h}"
            t_last, n = time.perf_counter(), 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    self.status = "read failed, reopening"
                    break
                n += 1
                now = time.perf_counter()
                if now - t_last >= 1.0:
                    self.measured_fps = n / (now - t_last)
                    t_last, n = now, 0
                if self.overlay:
                    clock = time.strftime("%H:%M:%S")
                    label = f"{self.name}  {w}x{h}  {self.measured_fps:4.1f} fps  {clock}"
                    cv2.putText(
                        frame,
                        label,
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 0),
                        3,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        label,
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                self._publish(frame)
            cap.release()
            self._placeholder("disconnected")
            time.sleep(RETRY_S)

    def wait_frame(self, last_id: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id != last_id, timeout=timeout)
            return self.frame_id, self.jpeg


def index_html(cameras: dict[str, Camera]) -> bytes:
    tiles = "".join(
        f'<figure><img src="/stream/{n}" alt="{n}"><figcaption>{n} '
        f'<code>{c.path}</code> · <a href="/snapshot/{n}.jpg" download>snapshot</a>'
        f"</figcaption></figure>"
        for n, c in cameras.items()
    )
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>SO-101 cameras</title>
<style>
body{{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif}}
main{{display:flex;flex-wrap:wrap;gap:12px;padding:12px}}
figure{{margin:0;flex:1 1 480px;max-width:960px}}
img{{width:100%;background:#000;display:block}}
figcaption{{padding:6px 2px}} a{{color:#8cf}} code{{color:#aaa}}
</style></head><body><main>{tiles}</main></body></html>""".encode()


def make_handler(cameras: dict[str, Camera]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 (http.server API)
            path = self.path.split("?")[0]
            if path == "/":
                return self._send(200, "text/html; charset=utf-8", index_html(cameras))
            if path == "/stats":
                stats = {
                    n: {"path": str(c.path), "status": c.status, "fps": round(c.measured_fps, 1)}
                    for n, c in cameras.items()
                }
                return self._send(200, "application/json", json.dumps(stats, indent=2).encode())
            if path.startswith("/snapshot/"):
                cam = cameras.get(path.removeprefix("/snapshot/").removesuffix(".jpg"))
                if cam and cam.jpeg:
                    return self._send(200, "image/jpeg", cam.jpeg)
                return self._send(404, "text/plain", b"unknown camera")
            if path.startswith("/stream/"):
                cam = cameras.get(path.removeprefix("/stream/"))
                if not cam:
                    return self._send(404, "text/plain", b"unknown camera")
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        last, jpeg = cam.wait_frame(last)
                        if jpeg is None:
                            continue
                        self.wfile.write(
                            f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        )
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return  # browser tab closed
            return self._send(404, "text/plain", b"not found")

    return Handler


def load_cameras(args: argparse.Namespace) -> dict[str, dict]:
    if args.camera:
        return {Path(p).name: {"index_or_path": p} for p in args.camera}
    robot = yaml.safe_load((REPO / "config" / "robot.yaml").read_text())
    cams = robot.get("cameras") or {}
    if not cams:
        raise SystemExit("No cameras in config/robot.yaml; pass --camera /dev/videoN")
    return cams


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--camera", action="append", help="device path, repeatable (default: robot.yaml)"
    )
    p.add_argument(
        "--host", default="0.0.0.0", help="bind address (0.0.0.0 = reachable from the Mac)"
    )
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100")
    p.add_argument("--no-overlay", action="store_true", help="no name/fps text in the image")
    args = p.parse_args()

    cameras = {
        name: Camera(name, cfg, args.quality, not args.no_overlay)
        for name, cfg in load_cameras(args).items()
    }
    server = ThreadingHTTPServer((args.host, args.port), make_handler(cameras))
    server.daemon_threads = True
    print(f"Streaming {', '.join(f'{n} ({c.path})' for n, c in cameras.items())}")
    print(
        f"Open http://<vm-ip>:{args.port}  (e.g. http://192.168.64.4:{args.port}). Ctrl+C to stop.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
