"""The robot behind a web page: task buttons, STOP, Missed!, Talk, the robot's mood, what it says, live cameras.

    just demo                 # then open http://localhost:8000
    just demo --dry-run       # nothing moves: stages are pretended (and sometimes "miss" on purpose)
    just demo --extra "--n-action-steps 25 --stage santa=outputs/pulled/pick_santa_dagger_act_005000"

Same robot as `just voice` (voice.py): the same commands, songs, angry voice and orchestrators. The terminal
keeps working too (Enter to speak, or type a command). The page doesn't open the cameras itself: while a policy
runs, the orchestrator writes its frames to outputs/live/ (--live) and the page shows them.

Standard library only (http.server): no extra packages.
"""

from __future__ import annotations

import argparse
import json
import shlex
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import voice as v

HERE = Path(__file__).resolve().parent
LIVE = HERE / "outputs" / "live"
PAGE = HERE / "demo.html"

# The page's buttons: the spec's six tasks plus the two whole runs, mapped to voice.py commands.
TASKS = [
    {"id": "pick_box", "command": "box"},
    {"id": "pick_lighthouse", "command": "lighthouse"},
    {"id": "pick_santa", "command": "santa"},
    {"id": "stack_1", "command": "first cube"},
    {"id": "stack_2", "command": "second cube"},
    {"id": "push", "command": "push"},
    {"id": "build_tower", "command": "build the tower"},
    {"id": "all_objects", "command": "all objects"},
]


class Demo:
    def __init__(self, args: argparse.Namespace):
        LIVE.mkdir(parents=True, exist_ok=True)
        self.voice = v.make_voice()
        self.runner = v.Runner(self.voice, args.dry_run, shlex.split(args.extra), args.check, args.dry_seconds,
                               args.dry_miss, live=LIVE)
        self.listen_seconds = args.listen
        self.dry_run = args.dry_run
        self.by_name = {c.name: c for c in v.COMMANDS}

    def state(self, since: int) -> dict:
        import time

        cams = sorted(p.stem for p in LIVE.glob("*.jpg") if time.time() - p.stat().st_mtime < 3)
        return {
            "mood": v.mood(self.runner),
            "busy": self.runner.busy(),
            "stage": self.runner.stage,
            "music": self.runner.music.playing(),
            "listening": self.voice.listening,
            "dry_run": self.dry_run,
            "speech": bool(self.voice.client),
            "cameras": cams,
            "events": v.FEED.since(since),
        }

    def task(self, task_id: str) -> str:
        task = next((t for t in TASKS if t["id"] == task_id), None)
        if task is None:
            return f"unknown task {task_id}"
        v.FEED.add("user", f"[{task_id}]")
        self.runner.start(self.by_name[task["command"]])
        return "ok"

    def talk(self) -> str:
        if self.voice.listening:
            return "already listening"

        def go() -> None:
            text = self.voice.listen(self.listen_seconds)
            if text:
                v.handle(text, self.voice, self.runner)

        threading.Thread(target=go, daemon=True).start()
        return "ok"


def make_handler(demo: Demo):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # keep the terminal for the robot
            pass

        def send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json(self, data, code: int = 200) -> None:
            self.send(code, json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:
            path, _, query = self.path.partition("?")
            if path in ("/", "/index.html"):
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                since = int(dict(q.split("=", 1) for q in query.split("&") if "=" in q).get("since", 0) or 0)
                self.json(demo.state(since))
            elif path == "/api/tasks":
                self.json(TASKS)
            elif path.startswith("/live/") and path.endswith(".jpg"):
                f = LIVE / Path(path).name
                if f.exists():
                    self.send(200, f.read_bytes(), "image/jpeg")
                else:
                    self.send(404, b"", "text/plain")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            if self.path == "/api/task":
                msg = demo.task(str(body.get("id", "")))
            elif self.path == "/api/stop":
                v.FEED.add("user", "[STOP]")
                threading.Thread(target=demo.runner.stop, daemon=True).start() if demo.runner.busy() else None
                msg = "ok"
            elif self.path == "/api/missed":
                v.FEED.add("user", "[Missed!]")
                threading.Thread(target=demo.runner.oops, daemon=True).start()
                msg = "ok"
            elif self.path == "/api/talk":
                msg = demo.talk()
            elif self.path == "/api/say":  # a typed command from the page
                text = str(body.get("text", "")).strip()
                threading.Thread(target=v.handle, args=(text, demo.voice, demo.runner), daemon=True).start()
                msg = "ok"
            else:
                return self.json({"error": "not found"}, 404)
            self.json({"result": msg})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    v.add_options(parser)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    demo = Demo(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(demo))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Demo page: http://localhost:{args.port}" + ("  [DRY RUN: the robot won't move]" if args.dry_run else ""))
    demo.voice.say("Hello! I'm ready. Tell me what to do.")
    v.repl(demo.voice, demo.runner, args.listen, prompt="[Enter] to speak, or type a command (the page works too) > ")
    server.shutdown()
    demo.voice.say("Goodbye.")


if __name__ == "__main__":
    main()
