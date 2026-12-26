"""cluster/jobs/timed_run.py end to end on smoke_free (one small training set), with a stand-in for OpenRouter on
localhost. Needs PRISM on PATH:  pytest cluster/checks/test_timed_run.py
"""
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RULES = json.dumps({"rules": [{"condition": "true", "action": "right"}]})


@pytest.fixture
def server():
    """An OpenAI-compatible endpoint: answers RULES to the key `good`, 401 to any other."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            ok = self.headers["Authorization"] == "Bearer good"
            body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "stand-in", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": RULES}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}} if ok else
                {"error": {"message": "API key expired.", "code": 401}}).encode()
            self.send_response(200 if ok else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


@pytest.mark.skipif(not shutil.which("prism"), reason="PRISM not on PATH")
@pytest.mark.parametrize("key, code", [("good", 0), ("expired", 3)])
def test_a_run_is_timed_and_failed_requests_are_reported(tmp_path, server, key, code):
    cmd = [sys.executable, str(REPO / "cluster/jobs/timed_run.py"), "smoke_free", "--out-root", str(tmp_path), "--name",
           "r", "--determinize", "--set", f"llm.openrouter.base_url={server}", "--set", "planner.repair=2"]
    env = {**os.environ, "OPENROUTER_API_KEY": key, "RUNS_AT_ONCE": "4"}
    done = subprocess.run(cmd, cwd=REPO / "artifact", env=env, capture_output=True, text=True)
    assert done.returncode == code, done.stdout + done.stderr
    wall = json.loads((tmp_path / "r/seed_none_1/wall.json").read_text())
    assert (wall["failed_requests"] > 0) == ("NOT CLEAN" in done.stdout) == (key == "expired")
    assert wall["runs_at_once"] == 4 and wall["pick_s"] > 0 and wall["determinize_s"] > 0
    assert wall["loop_s"] + wall["pick_s"] <= wall["run_s"] < wall["elapsed_s"]
    again = subprocess.run(cmd, cwd=REPO / "artifact", env=env, capture_output=True, text=True)
    assert again.returncode == 1 and "finished already" in again.stderr      # never overwrites a finished run
