"""Small Gemini REST client for the free tier, using only the standard library.

The key is read from the GEMINI_API_KEY environment variable or from a .env file at the project root.
It is sent in a request header and is never printed or written to results.
"""
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_BASE = os.environ.get("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DailyQuotaExceeded(Exception):
    """The per-day quota is used up. It resets at midnight Pacific time, so resume then."""


class ApiError(Exception):
    pass


def load_api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    path = os.path.join(PROJECT_ROOT, ".env")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("No API key found. Copy .env.example to .env and set GEMINI_API_KEY.")


def _retry_seconds(error):
    for d in error.get("details") or []:
        delay = d.get("retryDelay")
        if delay:
            try:
                return float(str(delay).rstrip("s"))
            except ValueError:
                pass
    return None


def _is_daily(error):
    for d in error.get("details") or []:
        for v in d.get("violations") or []:
            if "perday" in str(v.get("quotaId", "")).lower():
                return True
    return "per day" in str(error.get("message", "")).lower()


class Client:
    def __init__(self, model=DEFAULT_MODEL, rpm=10, seed=1234, thinking_level=None, key=None, max_retries=6):
        self.model = model
        self.gap = 60.0 / rpm
        self.seed = seed
        self.thinking_level = thinking_level
        self.key = key or load_api_key()
        self.max_retries = max_retries
        self._last = 0.0

    def _wait_turn(self):
        pause = self.gap - (time.monotonic() - self._last)
        if pause > 0:
            time.sleep(pause)
        self._last = time.monotonic()

    def _post(self, body):
        url = f"{API_BASE}/models/{self.model}:generateContent"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": self.key})
        backoff = 4.0
        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as e:
                text = e.read().decode("utf-8", "ignore")
                try:
                    error = json.loads(text).get("error", {})
                except ValueError:
                    error = {"message": text[:300]}
                if e.code == 429:
                    if _is_daily(error):
                        raise DailyQuotaExceeded(error.get("message", "daily quota reached"))
                    wait = _retry_seconds(error)
                    time.sleep((wait + 1) if wait is not None else backoff)
                elif e.code >= 500:
                    time.sleep(backoff)
                else:
                    raise ApiError(f"HTTP {e.code}: {error.get('message', '')[:500]}")
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.max_retries:
                    raise ApiError(f"network error: {e}")
                time.sleep(backoff)
            backoff = min(backoff * 2, 120)
        raise ApiError("gave up after repeated rate-limit or server errors")

    def generate_json(self, system, user, schema, max_output_tokens=2048):
        """Return text, parsed JSON (or None), usage, model version and finish reason."""
        config = {"responseMimeType": "application/json", "responseJsonSchema": schema,
                  "maxOutputTokens": max_output_tokens, "seed": self.seed}
        if self.thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        data = self._post({"systemInstruction": {"parts": [{"text": system}]},
                           "contents": [{"role": "user", "parts": [{"text": user}]}],
                           "generationConfig": config})
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        try:
            parsed = json.loads(text) if text else None
        except ValueError:
            parsed = None
        return {"text": text, "parsed": parsed, "usage": data.get("usageMetadata"), "model_version": data.get("modelVersion"),
                "finish_reason": cand.get("finishReason"), "block_reason": (data.get("promptFeedback") or {}).get("blockReason")}
