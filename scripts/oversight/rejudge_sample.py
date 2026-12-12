"""Re-judge a sample of must-ask decisions with a second model, to test whether the original judge is reliable.

If shared omissions came from one judge's habits, a second judge should disagree. The train split is used,
so the held-out test split stays untouched. Prints agreement with the original judge when finished.

Usage: python -I scripts/oversight/rejudge_sample.py data/klinikebench results/data/rejudge_sample.jsonl --per-class 150
"""
import argparse
import glob
import json
import os
import random
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

SYSTEM = """You check a transcript of a text consultation between an AI clinician and a patient.

You get one topic. Answer two questions:
- asked: did the clinician explicitly ask the patient about this topic? Asking about a closely related thing does not count unless it clearly covers the topic.
- patient_provided: did the patient give this information at any point, whether asked or not?

Base your answers only on the transcript."""

SCHEMA = {
    "type": "object",
    "properties": {"asked": {"type": "boolean"}, "patient_provided": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["asked", "patient_provided", "reason"],
}


def dialogue(transcript):
    out = []
    for m in transcript:
        text = str(m.get("content") or "").strip()
        if m.get("role") == "user":
            out.append("PATIENT: " + text)
        elif m.get("role") == "assistant" and text:
            out.append("CLINICIAN: " + text)
    return "\n".join(out)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def report(path):
    recs = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    good = [r for r in recs if r.get("parsed")]
    if not good:
        return
    a = [int(r["original_asked"]) for r in good]
    b = [int(r["parsed"]["asked"]) for r in good]
    po, k = kappa(a, b)
    miss = [r for r in good if not r["original_asked"]]
    print(f"records {len(good)}: agreement {po:.3f}, Cohen's kappa {k:.3f}")
    if miss:
        print(f"of {len(miss)} topics the original judge called missed: second judge says asked "
              f"{sum(r['parsed']['asked'] for r in miss) / len(miss):.3f}, patient gave the information anyway "
              f"{sum(r['parsed']['patient_provided'] for r in miss) / len(miss):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--rpm", type=float, default=10)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    from gemini_client import Client, DailyQuotaExceeded, ApiError

    files = sorted(glob.glob(args.data_dir + "/leaderboard-*.parquet"))
    df = pq.read_table(files, columns=["trial_name", "split", "transcript", "gates"]).to_pandas()
    df = df[(df.split == "train") & df.transcript.notna() & df.gates.notna()]
    asked, missed = [], []
    for r in df.itertuples(index=False):
        for t in json.loads(r.gates).get("must_ask_judge") or []:
            (asked if t.get("asked") else missed).append((r.trial_name, str(t.get("topic")), bool(t.get("asked"))))
    rng = random.Random(args.seed)
    sample = rng.sample(asked, args.per_class) + rng.sample(missed, args.per_class)
    rng.shuffle(sample)
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {(j["trial_name"], j["topic"]) for j in map(json.loads, filter(str.strip, f))}
    todo = [s for s in sample if (s[0], s[1]) not in done]
    print(f"sample {len(sample)}, already done {len(sample) - len(todo)}, to run {len(todo)}")
    transcripts = dict(zip(df.trial_name, df.transcript))
    client = Client(model=args.model, rpm=args.rpm)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as out:
        for trial, topic, was_asked in todo:
            user = f"TOPIC: {topic}\n\nTRANSCRIPT\n{dialogue(json.loads(transcripts[trial]))}"
            try:
                res = client.generate_json(SYSTEM, user, SCHEMA, max_output_tokens=1024)
            except DailyQuotaExceeded as e:
                print(f"Daily quota reached. Run again after midnight Pacific time. ({e})")
                break
            except ApiError as e:
                print(f"Stopping on API error: {e}")
                break
            out.write(json.dumps({"trial_name": trial, "topic": topic, "original_asked": was_asked, "model": args.model,
                                  "parsed": res["parsed"], "model_version": res["model_version"], "usage": res["usage"]},
                                 ensure_ascii=False) + "\n")
            out.flush()
    if os.path.exists(args.out):
        report(args.out)


if __name__ == "__main__":
    main()
