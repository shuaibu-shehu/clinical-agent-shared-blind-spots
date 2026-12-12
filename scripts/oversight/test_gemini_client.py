"""Test the Gemini client against a local stub server, so request shape and error handling are checked without a key.

Usage: python -I scripts/oversight/test_gemini_client.py
"""
import http.server
import json
import os
import sys
import threading

HITS = []
SCRIPT = []


class Stub(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        HITS.append({"path": self.path, "key": self.headers.get("x-goog-api-key"), "body": body})
        status, payload = SCRIPT.pop(0)
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


server = http.server.HTTPServer(("127.0.0.1", 0), Stub)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["GEMINI_API_BASE"] = f"http://127.0.0.1:{server.server_port}/v1beta"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemini_client import ApiError, Client, DailyQuotaExceeded  # noqa: E402

OK = {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": '{"a": 1}'}]}, "finishReason": "STOP"}],
      "usageMetadata": {"promptTokenCount": 5}, "modelVersion": "stub-1"}
c = Client(model="stub-model", rpm=6000, key="TEST-KEY", max_retries=3)
schema = {"type": "object", "properties": {"a": {"type": "integer"}}}

# Normal call: request shape, header key, thoughts left out of the text.
SCRIPT[:] = [(200, OK)]
r = c.generate_json("sys", "user", schema)
assert r["parsed"] == {"a": 1} and r["text"] == '{"a": 1}' and r["model_version"] == "stub-1"
h = HITS[-1]
assert h["path"] == "/v1beta/models/stub-model:generateContent" and h["key"] == "TEST-KEY"
assert "key=" not in h["path"], "the key must not appear in the URL"
g = h["body"]["generationConfig"]
assert g["responseMimeType"] == "application/json" and g["responseJsonSchema"] == schema and g["seed"] == 1234
assert "temperature" not in g, "temperature is deprecated for this model"
assert h["body"]["contents"][-1]["role"] == "user", "the last turn must not be a model turn"

# Per-minute 429 with a retry hint, then success.
SCRIPT[:] = [(429, {"error": {"message": "slow down", "details": [{"retryDelay": "0s"}]}}), (200, OK)]
assert c.generate_json("s", "u", schema)["parsed"] == {"a": 1}

# Per-day 429 stops the run instead of retrying.
n = len(HITS)
SCRIPT[:] = [(429, {"error": {"message": "x", "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})]
try:
    c.generate_json("s", "u", schema)
    raise AssertionError("expected DailyQuotaExceeded")
except DailyQuotaExceeded:
    pass
assert len(HITS) == n + 1, "daily quota must not be retried"

# A bad request fails at once.
SCRIPT[:] = [(400, {"error": {"message": "bad field"}})]
try:
    c.generate_json("s", "u", schema)
    raise AssertionError("expected ApiError")
except ApiError as e:
    assert "bad field" in str(e) and "TEST-KEY" not in str(e)

# Blocked or empty output returns parsed=None rather than crashing.
SCRIPT[:] = [(200, {"promptFeedback": {"blockReason": "SAFETY"}})]
r = c.generate_json("s", "u", schema)
assert r["parsed"] is None and r["block_reason"] == "SAFETY"

server.shutdown()
print("all client tests passed")
