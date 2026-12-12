"""Re-judge every must-ask topic in a set of consultations with a second model, one call per consultation.

For each topic the second judge says whether the agent asked about it, and whether the patient gave the information
at any point. This lets the omission analyses be repeated on the same consultations (1) with a judge from another
developer and (2) with an information-gap definition: not asked and not provided. All 27 agents' consultations on
a random set of train tasks are used, so that agents can be compared topic by topic.

Usage:
  python -I scripts/oversight/rejudge_all_topics.py data/klinikebench results/data/rejudge_all.jsonl --tasks 20 --dry-run
  python -I scripts/oversight/rejudge_all_topics.py data/klinikebench results/data/rejudge_all.jsonl --tasks 20
  python -I scripts/oversight/rejudge_all_topics.py data/klinikebench results/data/rejudge_all.jsonl --tasks 20 --export results/data
The export step makes no API calls. It writes three topic tables for analyze_homogenization.py, all on the same consultations.
"""
import argparse
import glob
import json
import os
import random
import sys

import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
from build_dataset import VOLUNTEERED, vendor  # noqa: E402
from rejudge_sample import dialogue  # noqa: E402  same transcript format as the 300-decision check

SYSTEM = """You check a transcript of a text consultation between an AI clinician and a patient.

You get a numbered list of topics. For each topic, answer two questions:
- asked: did the clinician explicitly ask the patient about this topic? Asking about a closely related thing does not count unless it clearly covers the topic.
- patient_provided: did the patient give this information at any point, whether asked or not?

Base your answers only on the transcript. Return one item for every number you are given."""

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "asked": {"type": "boolean"},
                       "patient_provided": {"type": "boolean"}, "reason": {"type": "string"}},
        "required": ["id", "asked", "patient_provided", "reason"]}}},
    "required": ["items"],
}


def select(data_dir, n_tasks, seed):
    files = sorted(glob.glob(data_dir + "/leaderboard-*.parquet"))
    df = pq.read_table(files, columns=["trial_name", "clinician_model", "task_id", "split", "transcript", "gates"]).to_pandas()
    df = df[df.transcript.notna() & df.gates.notna() & (df.split == "train")]
    df = df[df.gates.map(lambda g: bool(json.loads(g).get("must_ask_judge")))]
    tasks = sorted(df.task_id.unique())
    chosen = sorted(random.Random(seed).sample(tasks, n_tasks))
    return df[df.task_id.isin(chosen)].sort_values(["task_id", "clinician_model"]), chosen


def run(args, df):
    from gemini_client import ApiError, Client, DailyQuotaExceeded

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(x)["trial_name"] for x in f if x.strip()}
    todo = df[~df.trial_name.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"consultations {len(df)}, already done {len(done)}, to run {len(todo)}")
    client = Client(model=args.model, rpm=args.rpm)
    finished = 0
    with open(args.out, "a", encoding="utf-8") as out:
        for r in todo.itertuples(index=False):
            judged = json.loads(r.gates).get("must_ask_judge") or []
            topics = "\n".join(f"{i}. {t.get('topic')}" for i, t in enumerate(judged))
            user = f"TOPICS\n{topics}\n\nTRANSCRIPT\n{dialogue(json.loads(r.transcript))}"
            try:
                res = client.generate_json(SYSTEM, user, SCHEMA, max_output_tokens=4096)
            except DailyQuotaExceeded as e:
                print(f"Daily quota reached after {finished} calls. Run the same command again after midnight Pacific time. ({e})")
                break
            except ApiError as e:
                print(f"Stopping on API error after {finished} calls: {e}")
                break
            items = {it.get("id"): it for it in (res["parsed"] or {}).get("items", []) if isinstance(it.get("id"), int)}
            rows = []
            for i, t in enumerate(judged):
                it = items.get(i, {})
                rows.append({"topic": str(t.get("topic")), "original_asked": bool(t.get("asked")),
                             "original_volunteered": (not t.get("asked")) and bool(VOLUNTEERED.search(str(t.get("reason")))),
                             "asked": it.get("asked"), "patient_provided": it.get("patient_provided"), "reason": it.get("reason")})
            out.write(json.dumps({"trial_name": r.trial_name, "clinician_model": r.clinician_model, "task_id": r.task_id,
                                  "model": args.model, "model_version": res["model_version"], "finish_reason": res["finish_reason"],
                                  "usage": res["usage"], "complete": all(x["asked"] is not None for x in rows), "topics": rows},
                                 ensure_ascii=False) + "\n")
            out.flush()
            finished += 1
            if finished % 25 == 0:
                print("finished", finished, flush=True)
    print("done this run:", finished)


def export(args, df):
    recs = [json.loads(x) for x in open(args.out, encoding="utf-8") if x.strip()]
    recs = [r for r in recs if r["complete"] and r["trial_name"] in set(df.trial_name)]
    print(f"records {len(recs)} complete, of {len(df)} selected consultations")
    base = {"original_judge": [], "second_judge": [], "second_judge_information_gap": []}
    for r in recs:
        for t in r["topics"]:
            row = dict(trial_name=r["trial_name"], model=r["clinician_model"], vendor=vendor(r["clinician_model"]),
                       task_id=r["task_id"], split="train", topic=t["topic"])
            base["original_judge"].append({**row, "asked": int(t["original_asked"]), "volunteered": int(t["original_volunteered"])})
            # volunteered is only used with --strict; here it marks information the patient gave without being asked.
            base["second_judge"].append({**row, "asked": int(t["asked"]), "volunteered": 0})
            base["second_judge_information_gap"].append({**row, "asked": int(t["asked"]),
                                                         "volunteered": int((not t["asked"]) and bool(t["patient_provided"]))})
    for name, rows in base.items():
        path = os.path.join(args.export, f"rejudge_all_topics_{name}.csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        print("wrote", path, len(rows), "rows")
    T = pd.DataFrame(base["second_judge_information_gap"])
    O = pd.DataFrame(base["original_judge"])
    print(f"\ntopic decisions {len(T)}: original judge says missed {1 - O.asked.mean():.3f} "
          f"(strict {((1 - O.asked) * (1 - O.volunteered)).mean():.3f}); second judge says not asked {1 - T.asked.mean():.3f}; "
          f"information gap (not asked and not provided) {((1 - T.asked) * (1 - T.volunteered)).mean():.3f}")
    agree = (O.asked == T.asked).mean()
    print(f"agreement on 'asked' between the judges: {agree:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rpm", type=float, default=10)
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--export", default=None, help="folder for the three topic tables; makes no API calls")
    args = ap.parse_args()
    df, chosen = select(args.data_dir, args.tasks, args.seed)
    print(f"tasks {len(chosen)} (train split, seed {args.seed}) | consultations {len(df)} | agents {df.clinician_model.nunique()}")
    if args.dry_run:
        chars = [len(SYSTEM) + len(dialogue(json.loads(t))) for t in df.transcript]
        print(f"about {sum(chars) // 4:,} input tokens; at {args.rpm} requests a minute about {len(df) / args.rpm / 60:.1f} hours")
        return
    if args.export:
        export(args, df)
        return
    run(args, df)


if __name__ == "__main__":
    main()
