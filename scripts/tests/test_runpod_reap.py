"""runpod_reap.sh 對 RunPod REST API v2 的行為（本機假伺服器，不連外）。"""
import datetime
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "runpod_reap.sh"


def pod(pod_id, minutes, status="RUNNING"):
    created = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=minutes)
    return {"id": pod_id, "name": pod_id, "status": status, "cost": 0.6,
            "createdAt": created.strftime("%Y-%m-%dT%H:%M:%SZ")}


@pytest.fixture
def runpod():
    state = {"pages": {"": ([], None)}, "deleted": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            cursor = self.path.partition("&cursor=")[2]
            pods, following = state["pages"][cursor]
            body = json.dumps({"pods": pods, "pagination": {"nextCursor": following, "hasNextPage": bool(following)}})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_DELETE(self):
            state["deleted"].append(self.path)
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["base"] = f"http://127.0.0.1:{server.server_port}/v2"
    yield state
    server.shutdown()


def reap(state, *args):
    env = {**os.environ, "RUNPOD_API_KEY": "test", "RUNPOD_API_BASE": state["base"], "no_proxy": "*"}
    return subprocess.run(["/bin/bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=30)


def test_no_pods(runpod):
    r = reap(runpod)
    assert r.returncode == 0 and "沒有任何機器" in r.stdout


def test_lists_every_page_without_killing(runpod):
    runpod["pages"] = {"": ([pod("new", 5)], "c2"), "c2": ([pod("old", 90), pod("gone", 95, "TERMINATED")], None)}
    r = reap(runpod)
    assert r.returncode == 0
    assert "new" in r.stdout and "old" in r.stdout and "gone" not in r.stdout
    assert "US$0.90" in r.stdout
    assert runpod["deleted"] == []


def test_kills_only_pods_over_the_limit(runpod):
    runpod["pages"] = {"": ([pod("new", 5), pod("old", 90)], None)}
    r = reap(runpod, "--kill-older-than", "30")
    assert r.returncode == 0 and runpod["deleted"] == ["/v2/pods/old"]


def test_unreachable_api_is_an_error(runpod):
    runpod["base"] = "http://127.0.0.1:9/v2"
    r = reap(runpod)
    assert r.returncode == 1 and "查不到機器清單" in r.stdout
