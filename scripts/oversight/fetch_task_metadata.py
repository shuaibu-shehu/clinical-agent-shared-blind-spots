"""Save per-task metadata (severity, specialty, age, gender) from the public KlinikeBench task files.

Usage: python -I scripts/oversight/fetch_task_metadata.py data/klinikebench
Writes <dir>/tasks_metadata.csv. Files are read as data; nothing from them is executed.
"""
import csv
import glob
import json
import re
import sys
import time
import urllib.parse
import urllib.request

import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/anon-caa-neurips/klinikebench/raw/main/tasks/"


def fetch(path):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "research-script/1.0"})
    for wait in (2, 5, 15, None):
        try:
            return urllib.request.urlopen(req, timeout=40).read().decode("utf-8", "ignore")
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def field(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else ""


def main(data_dir):
    files = sorted(glob.glob(data_dir + "/leaderboard-*.parquet"))
    tasks = sorted(set(pq.read_table(files, columns=["task_id"]).column("task_id").to_pylist()))
    rows = []
    for i, t in enumerate(tasks):
        q = urllib.parse.quote(t)
        toml = fetch(q + "/task.toml")
        persona = json.loads(fetch(q + "/environment/task.json")).get("medical_persona") or {}
        rows.append({
            "task_id": t,
            "domain": field(r'domain\s*=\s*"([^"]+)"', toml),
            "severity": field(r'severity\s*=\s*"([^"]+)"', toml),
            "difficulty": field(r'difficulty\s*=\s*"([^"]+)"', toml),
            "n_required_tools": field(r"n_required_tools\s*=\s*(\d+)", toml),
            "n_must_ask_topics": field(r"n_must_ask_topics\s*=\s*(\d+)", toml),
            "age": persona.get("age", ""),
            "gender": persona.get("gender", ""),
        })
        if (i + 1) % 100 == 0:
            print("fetched", i + 1, flush=True)
        time.sleep(0.02)
    with open(data_dir + "/tasks_metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", len(rows), "tasks")


if __name__ == "__main__":
    main(sys.argv[1])
