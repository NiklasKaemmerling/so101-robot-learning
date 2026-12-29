"""Live dashboard process for scripts/evaluation/rollout_live.py: tracks the cubes, labels the subtasks and serves the page."""

import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from label_eval import SUBTASKS, H, W, label, look, summarize

MARK, TIMEOUT = (158, 118), 60


class View:
    def __init__(self, policy):
        self.jpeg, self.number = {}, 0
        self.new = threading.Condition()
        parts = Path(policy).parts
        self.state = {"policy": " ".join(parts[-4:-3] + parts[-2:-1]) or policy, "running": False}


def serve(frames, policy, host, port):
    signal.signal(
        signal.SIGINT, signal.SIG_IGN
    )  # Ctrl+C is for the robot program, which then ends this one
    view = View(policy)
    page = Path(__file__).with_name("live_view.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, kind, body):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    self.reply("text/html; charset=utf-8", page)
                elif path == "/state":
                    self.reply("application/json", json.dumps(view.state).encode())
                elif path in ("/overhead", "/wrist"):
                    self.stream(path[1:])
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def stream(self, camera):
            self.connection.settimeout(10)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = 0
            while True:
                with view.new:
                    view.new.wait_for(lambda: view.number != seen, timeout=5)
                    seen, jpeg = view.number, view.jpeg.get(camera)
                if jpeg:
                    self.wfile.write(
                        b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                        + jpeg
                        + b"\r\n"
                    )

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as e:
        print(f"No live view: {e}", flush=True)
        while frames.get() is not None:
            pass
        return
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Live view: http://{'localhost' if host == '127.0.0.1' else host}:{port}", flush=True)

    cubes, clear, hands, grip, t, ticks = [], [], [], [], [], []
    start, next_label = None, 0.0
    while (item := frames.get()) is not None:
        now, tick, overhead, wrist, g, shadow = item
        if start is None:
            start = now
        c, away, hand = look(cv2.resize(overhead, (W, H), interpolation=cv2.INTER_AREA)[None], MARK)
        cubes.append(c[0])
        clear.append(away[0])
        hands.append(hand[0])
        grip.append(g)
        t.append(now - start)
        ticks.append(tick)
        jpegs = {
            n: cv2.imencode(
                ".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75]
            )[1].tobytes()
            for n, im in (("overhead", overhead), ("wrist", wrist))
        }
        with view.new:
            view.jpeg = jpegs
            view.number += 1
            view.new.notify_all()
        if now < next_label or len(t) < 5:
            continue
        begin = time.monotonic()
        rows = label(
            np.stack(cubes),
            np.array(clear),
            np.array(hands),
            np.array(grip),
            np.array(t),
            MARK,
            TIMEOUT,
        )
        k = max(len(t) - 30, 0)
        view.state = {
            **view.state,
            "running": True,
            "shadow": shadow,
            "seconds": round(t[-1], 1),
            "rows": rows,
            "summary": summarize(rows, t[-1] / 60),
            "subtasks": SUBTASKS,
            "timeout": TIMEOUT,
            "cubes": [[round(float(v) * 2) for v in q[:2]] if q[2] > 60 else None for q in c[0]],
            "hz": round((ticks[-1] - ticks[k]) / max(t[-1] - t[k], 0.01), 1),
        }
        next_label = now + max(
            0.4, 5 * (time.monotonic() - begin)
        )  # long runs take longer to label
    view.state = {**view.state, "running": False}
    time.sleep(1.5)  # let open pages see that the run ended
