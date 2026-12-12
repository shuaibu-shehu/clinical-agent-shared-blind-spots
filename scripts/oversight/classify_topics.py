"""Classify each must-ask topic without looking at how often models missed it.

This lets the omission analyses remove unaskable keys, such as physical exam signs, by a rule that does
not depend on the outcome. About 60 calls, in batches. A clinician should check a sample of the result.

Usage: python -I scripts/oversight/classify_topics.py results/data/topic_omissions.csv results/data/topic_classes.csv
"""
import argparse
import csv
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

SYSTEM = """You help check a list of topics that a clinician was expected to ask a patient about during a text-only consultation.

For each numbered topic, choose one category:
- history: a clinician can ask the patient about this in a text conversation.
- exam_finding: it needs a physical examination by a clinician, such as a named clinical sign.
- test_result: it needs a laboratory or imaging result, not a question to the patient.
- not_a_question: it is a conclusion, an argument about the diagnosis, or too vague to ask.

Also set compound to true if the topic bundles two or more separate questions.
Return one item for every number you are given."""

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"},
                       "category": {"type": "string", "enum": ["history", "exam_finding", "test_result", "not_a_question"]},
                       "compound": {"type": "boolean"}},
        "required": ["id", "category", "compound"]}}},
    "required": ["items"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("topics")
    ap.add_argument("out")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--rpm", type=float, default=10)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--limit-batches", type=int, default=None)
    args = ap.parse_args()

    from gemini_client import Client, DailyQuotaExceeded, ApiError

    unique = sorted(pd.read_csv(args.topics).topic.dropna().astype(str).unique())
    done = set()
    if os.path.exists(args.out):
        done = set(pd.read_csv(args.out).topic.astype(str))
    todo = [t for t in unique if t not in done]
    print(f"unique topics {len(unique)}, already classified {len(done)}, to run {len(todo)}")
    client = Client(model=args.model, rpm=args.rpm)
    fresh = not os.path.exists(args.out)
    batches = 0
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if fresh:
            w.writerow(["topic", "category", "compound", "monitor_model"])
        for i in range(0, len(todo), args.batch):
            if args.limit_batches and batches >= args.limit_batches:
                break
            chunk = todo[i:i + args.batch]
            user = "\n".join(f"{n}. {t}" for n, t in enumerate(chunk))
            try:
                res = client.generate_json(SYSTEM, user, SCHEMA, max_output_tokens=4096)
            except DailyQuotaExceeded as e:
                print(f"Daily quota reached. Run again after midnight Pacific time. ({e})")
                break
            except ApiError as e:
                print(f"Stopping on API error: {e}")
                break
            for item in (res["parsed"] or {}).get("items", []):
                n = item.get("id")
                if isinstance(n, int) and 0 <= n < len(chunk):
                    w.writerow([chunk[n], item.get("category"), int(bool(item.get("compound"))), args.model])
            f.flush()
            batches += 1
    print("batches run", batches)
    if os.path.exists(args.out):
        C = pd.read_csv(args.out)
        print(C.category.value_counts().to_dict(), "| compound", int(C.compound.sum()), "of", len(C))


if __name__ == "__main__":
    main()
