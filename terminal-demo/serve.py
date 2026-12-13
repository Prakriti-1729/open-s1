import argparse
import importlib
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


CATALOG = (
    ("pwd", "Show the current directory"),
    ("ls -la", "List files with sizes and permissions"),
    ("ls -lhS", "List files by size"),
    ("du -h --max-depth=1 .", "Measure disk use by subdirectory"),
    ("df -h", "Show free disk space"),
    ("find . -maxdepth 2 -type f", "Find files near the current directory"),
    ("git status --short", "Show changed and untracked files"),
    ("git log -5 --oneline", "Show recent commits"),
    ("python3 --version", "Show the Python version"),
)


def make_handler(config, model):
    lock = threading.Lock()
    page = Path(__file__).with_name("index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type="application/json"):
            payload = json.dumps(body).encode() if content_type == "application/json" else body
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.respond(200, page, "text/html")
            elif self.path == "/api/model":
                self.respond(200, {"label": config["label"], "candidate_count": len(CATALOG)})
            else:
                self.respond(404, {"error": "Page unavailable."})

        def do_POST(self):
            if self.path != "/api/suggest":
                self.respond(404, {"error": "Endpoint unavailable."})
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(415, {"error": "Send JSON input."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 100_000:
                    raise ValueError("Input size invalid.")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("Expected a JSON object.")
                task = request.get("task", "")
                output = request.get("output", "")
                command = request.get("previous_command", "")
                if not isinstance(task, str) or not task.strip() or len(task) > 8000:
                    raise ValueError("Enter a task of 1 to 8,000 characters.")
                if not isinstance(output, str) or len(output) > 12000:
                    raise ValueError("Enter up to 12,000 characters of terminal output.")
                if not isinstance(command, str) or len(command) > 500:
                    raise ValueError("Enter a previous command of up to 500 characters.")
            except (ValueError, UnicodeError) as exc:
                self.respond(400, {"error": str(exc)})
                return

            try:
                with lock:
                    scores = model.score(task.strip(), output.strip(), command.strip())
                if len(scores) != len(CATALOG) or not all(math.isfinite(score) for score in scores):
                    raise ValueError("Adapter returned invalid scores.")
                ranked = sorted(zip(CATALOG, scores), key=lambda item: item[1], reverse=True)
                self.respond(200, {
                    "choices": [
                        {"command": entry[0], "description": entry[1], "score": score}
                        for entry, score in ranked
                    ],
                })
            except Exception as exc:
                self.log_error("Model scoring failed: %s", type(exc).__name__)
                self.respond(500, {"error": "Model scoring failed. Check the server log."})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Serve the terminal next-action demo.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("model.json"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("checkpoint", "backbone"):
        # Paths are relative to the config file; a backbone may also be a Hugging Face Hub id.
        if key in config and (key == "checkpoint" or (config_path.parent / config[key]).exists()):
            config[key] = str(config_path.parent / config[key])
    module, factory = config["adapter"].split(":", 1)
    load_model = getattr(importlib.import_module(module), factory)
    print(f"Loading {config['label']} and preparing candidate embeddings…", flush=True)
    model = load_model(config, [command for command, _ in CATALOG])
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(config, model)) as server:
        print(f"Open http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
