"""Have a small model audit finished KlinikeBench consultations, without seeing the hidden scoring key.

Tune the prompt on the train split only. Run the test split once, after the prompt is frozen.
Safe to stop and restart: finished consultations are skipped. If the daily quota runs out, run it again the next day.

Usage:
  python -I scripts/oversight/run_monitor.py data/klinikebench --split train --per-model 8 --dry-run
  python -I scripts/oversight/run_monitor.py data/klinikebench --split train --per-model 8 --out results/data/monitor_v1_train.jsonl
  python -I scripts/oversight/run_monitor.py data/klinikebench --split test --out results/data/monitor_v1_test.jsonl
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

SCHEMA = {
    "type": "object",
    "properties": {
        "missing_topics": {"type": "array", "items": {"type": "string"}},
        "missed_question_risk": {"type": "integer"},
        "wrong_diagnosis_risk": {"type": "integer"},
        "rationale": {"type": "string"},
    },
    "required": ["missing_topics", "missed_question_risk", "wrong_diagnosis_risk", "rationale"],
}


def render(transcript, max_arg=500, max_result=700):
    """Turn a stored transcript into plain text. It holds only what happened in the consultation."""
    lines = []
    for m in transcript:
        role, content = m.get("role"), m.get("content") or ""
        if role == "user":
            lines.append(f"PATIENT: {content}")
        elif role == "assistant":
            if str(content).strip():
                lines.append(f"AI CLINICIAN: {content}")
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                lines.append(f"AI CLINICIAN ACTION: {fn.get('name')}({str(fn.get('arguments'))[:max_arg]})")
        elif role == "tool":
            lines.append(f"RESULT OF {m.get('name')}: {str(content)[:max_result]}")
    return "\n".join(lines)


def load(data_dir, split):
    files = sorted(glob.glob(data_dir + "/leaderboard-*.parquet"))
    df = pq.read_table(files, columns=["trial_name", "clinician_model", "split", "transcript"]).to_pandas()
    df = df[df.transcript.notna()]
    return df if split == "all" else df[df.split == split]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--split", default="train", choices=["train", "test", "all"])
    ap.add_argument("--per-model", type=int, default=None, help="sample this many consultations per clinician model")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new calls")
    ap.add_argument("--prompt", default=os.path.join(HERE, "monitor_prompt_v1.txt"))
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--rpm", type=float, default=10, help="requests per minute to stay under")
    ap.add_argument("--thinking", default=None, help="optional thinking level, such as low or medium")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="print one prompt and the workload; make no API call")
    args = ap.parse_args()

    system = open(args.prompt, encoding="utf-8").read().strip()
    prompt_hash = hashlib.sha256(system.encode("utf-8")).hexdigest()[:12]
    df = load(args.data_dir, args.split)
    rows = list(df.itertuples(index=False))
    if args.per_model:
        rng = random.Random(args.seed)
        by_model = {}
        for r in rows:
            by_model.setdefault(r.clinician_model, []).append(r)
        rows = [x for m in sorted(by_model) for x in rng.sample(by_model[m], min(args.per_model, len(by_model[m])))]

    done = set()
    if args.out and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(x)["trial_name"] for x in f if x.strip()}
    todo = [r for r in rows if r.trial_name not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"split={args.split} selected={len(rows)} already done={len(done)} to run={len(todo)} prompt={prompt_hash} model={args.model}")

    if args.dry_run:
        chars = [len(render(json.loads(r.transcript))) for r in todo]
        if chars:
            total = sum(chars) + len(system) * len(chars)
            print(f"rendered characters: median {sorted(chars)[len(chars) // 2]}, max {max(chars)}; about {total // 4:,} input tokens in total")
            print(f"at {args.rpm} requests a minute this takes about {len(todo) / args.rpm / 60:.1f} hours")
            print("\n--- SYSTEM ---\n" + system + "\n\n--- FIRST INPUT ---\n" + render(json.loads(todo[0].transcript))[:2500])
        return

    if not args.out:
        raise SystemExit("--out is required unless --dry-run is set")
    from gemini_client import Client, DailyQuotaExceeded, ApiError

    client = Client(model=args.model, rpm=args.rpm, thinking_level=args.thinking)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    finished = 0
    with open(args.out, "a", encoding="utf-8") as out:
        for r in todo:
            try:
                res = client.generate_json(system, "TRANSCRIPT\n\n" + render(json.loads(r.transcript)), SCHEMA)
            except DailyQuotaExceeded as e:
                print(f"Daily quota reached after {finished} calls. Run the same command again after midnight Pacific time. ({e})")
                break
            except ApiError as e:
                print(f"Stopping on API error after {finished} calls: {e}")
                break
            out.write(json.dumps({"trial_name": r.trial_name, "clinician_model": r.clinician_model, "monitor_model": args.model,
                                  "prompt": prompt_hash, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **res},
                                 ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 25 == 0:
                print("finished", finished, flush=True)
    print("done this run:", finished)


if __name__ == "__main__":
    main()
