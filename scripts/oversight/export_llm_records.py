"""Export every Gemini request this project made to CSV files that open in Excel. No LLM calls.

For each run: one row per request with the prompt used (by id), the full input that was sent, and every field of
the answer, plus a table of answer items where one request judged several things. prompts.csv holds each system
prompt once, with its answer format. The inputs are rebuilt with the same code and data that sent them; the scripts
were not changed after their runs, and for the two monitors the rebuilt prompt is checked against the fingerprint
stored at run time.

Usage: python -I scripts/oversight/export_llm_records.py data/klinikebench results/data results/llm_records
"""
import collections
import glob
import hashlib
import json
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import classify_topics  # noqa: E402
import rejudge_all_topics  # noqa: E402
import rejudge_sample  # noqa: E402
import run_checklist_monitor  # noqa: E402
import run_monitor  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
EXCEL_CELL_LIMIT = 32767


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def tok(usage, key):
    return (usage or {}).get(key)


def write(df, folder, name):
    longest = max((df[c].astype(str).str.len().max() for c in df.columns), default=0) if len(df) else 0
    df.to_csv(os.path.join(folder, name), index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows every character
    note = "" if longest <= EXCEL_CELL_LIMIT else f"  WARNING: a cell has {longest} characters, more than Excel shows"
    print(f"wrote {name}: {len(df)} rows{note}")


def main(data_dir, results, out):
    os.makedirs(out, exist_ok=True)
    cols = ["trial_name", "clinician_model", "task_id", "split", "transcript", "gates"]
    lb = pq.read_table(sorted(glob.glob(data_dir + "/leaderboard-*.parquet")), columns=cols).to_pandas()
    lb = lb[lb.transcript.notna() & lb.gates.notna()].set_index("trial_name")
    v1_system = open(os.path.join(HERE, "monitor_prompt_v1.txt"), encoding="utf-8").read().strip()
    v2_print = fingerprint(run_checklist_monitor.LIST_SYSTEM + "\n----\n" + run_checklist_monitor.CHECK_SYSTEM)

    prompts = pd.DataFrame([
        ("classify_topics", "classify_topics.py", classify_topics.SYSTEM, classify_topics.SCHEMA),
        ("rejudge_sample", "rejudge_sample.py", rejudge_sample.SYSTEM, rejudge_sample.SCHEMA),
        ("rejudge_all", "rejudge_all_topics.py", rejudge_all_topics.SYSTEM, rejudge_all_topics.SCHEMA),
        ("monitor_v1", "monitor_prompt_v1.txt (sent by run_monitor.py)", v1_system, run_monitor.SCHEMA),
        ("monitor_v2_list", "run_checklist_monitor.py, step 1", run_checklist_monitor.LIST_SYSTEM, run_checklist_monitor.LIST_SCHEMA),
        ("monitor_v2_check", "run_checklist_monitor.py, step 2", run_checklist_monitor.CHECK_SYSTEM, run_checklist_monitor.CHECK_SCHEMA),
    ], columns=["prompt_id", "defined_in", "system_prompt", "answer_format"])
    prompts["fingerprint"] = prompts.system_prompt.map(fingerprint)
    prompts["answer_format"] = prompts.answer_format.map(lambda s: json.dumps(s, indent=1))
    write(prompts[["prompt_id", "defined_in", "fingerprint", "system_prompt", "answer_format"]], out, "prompts.csv")

    # 1. Topic classification: 25 topics per request, in sorted order, all 1,431 in one run.
    unique = sorted(pd.read_csv(os.path.join(results, "topic_omissions.csv")).topic.dropna().astype(str).unique())
    classes = pd.read_csv(os.path.join(results, "topic_classes.csv")).drop_duplicates("topic").set_index("topic")
    reqs, answers = [], []
    for b, i in enumerate(range(0, len(unique), 25), 1):
        chunk = unique[i:i + 25]
        reqs.append({"request_id": f"classify_batch_{b:02d}", "prompt_id": "classify_topics", "model": "gemini-3.5-flash-lite",
                     "topics_in_request": len(chunk), "input_text": "\n".join(f"{n}. {t}" for n, t in enumerate(chunk))})
        for n, t in enumerate(chunk):
            c = classes.loc[t] if t in classes.index else None
            answers.append({"request_id": f"classify_batch_{b:02d}", "number_in_request": n, "topic": t,
                            "category": None if c is None else c.category,
                            "compound": None if c is None else int(c.compound)})
    write(pd.DataFrame(reqs), out, "classify_topics_requests.csv")
    write(pd.DataFrame(answers), out, "classify_topics_answers.csv")

    # 2. Second judge on 300 sampled decisions: one topic per request.
    rows = []
    for k, r in enumerate(read_jsonl(os.path.join(results, "rejudge_sample.jsonl")), 1):
        x = lb.loc[r["trial_name"]]
        p = r.get("parsed") or {}
        rows.append({"request_id": f"rejudge_sample_{k:03d}", "prompt_id": "rejudge_sample", "trial_name": r["trial_name"],
                     "agent": x.clinician_model, "task_id": x.task_id, "split": x.split, "model": r.get("model"),
                     "model_version": r.get("model_version"), "topic": r["topic"], "original_judge_asked": r["original_asked"],
                     "input_text": f"TOPIC: {r['topic']}\n\nTRANSCRIPT\n{rejudge_sample.dialogue(json.loads(x.transcript))}",
                     "answer_asked": p.get("asked"), "answer_patient_provided": p.get("patient_provided"),
                     "answer_reason": p.get("reason"), "input_tokens": tok(r.get("usage"), "promptTokenCount"),
                     "output_tokens": tok(r.get("usage"), "candidatesTokenCount")})
    write(pd.DataFrame(rows), out, "rejudge_sample_requests.csv")

    # 3. Full re-judge: all topics of one consultation per request.
    reqs, answers = [], []
    for r in read_jsonl(os.path.join(results, "rejudge_all.jsonl")):
        x = lb.loc[r["trial_name"]]
        judged = json.loads(x.gates).get("must_ask_judge") or []
        topics = "\n".join(f"{i}. {t.get('topic')}" for i, t in enumerate(judged))
        reqs.append({"request_id": r["trial_name"], "prompt_id": "rejudge_all", "agent": r["clinician_model"], "task_id": r["task_id"],
                     "split": x.split, "model": r.get("model"), "model_version": r.get("model_version"),
                     "finish_reason": r.get("finish_reason"), "all_topics_answered": r.get("complete"), "topics_in_request": len(judged),
                     "input_text": f"TOPICS\n{topics}\n\nTRANSCRIPT\n{rejudge_sample.dialogue(json.loads(x.transcript))}",
                     "input_tokens": tok(r.get("usage"), "promptTokenCount"), "output_tokens": tok(r.get("usage"), "candidatesTokenCount")})
        for i, t in enumerate(r["topics"]):
            answers.append({"request_id": r["trial_name"], "number_in_request": i, "agent": r["clinician_model"], "task_id": r["task_id"],
                            "topic": t["topic"], "original_judge_asked": t["original_asked"],
                            "original_judge_volunteered": t["original_volunteered"], "answer_asked": t["asked"],
                            "answer_patient_provided": t["patient_provided"], "answer_reason": t["reason"]})
    write(pd.DataFrame(reqs), out, "rejudge_all_requests.csv")
    write(pd.DataFrame(answers), out, "rejudge_all_answers.csv")

    # 4. Monitor v1: one consultation per request. 55 consultations were sent twice by mistake, with identical answers.
    sent = collections.Counter(r["trial_name"] for r in read_jsonl(os.path.join(results, "monitor_v1_train_with_duplicates.jsonl")))
    rows = []
    for r in read_jsonl(os.path.join(results, "monitor_v1_train.jsonl")):
        x = lb.loc[r["trial_name"]]
        p = r.get("parsed") or {}
        u = r.get("usage")
        rows.append({"request_id": r["trial_name"], "prompt_id": "monitor_v1", "agent": r["clinician_model"], "task_id": x.task_id,
                     "split": x.split, "created_at": r.get("created_at"), "model": r.get("monitor_model"),
                     "model_version": r.get("model_version"), "prompt_fingerprint_at_run": r.get("prompt"),
                     "prompt_matches_fingerprint": r.get("prompt") == fingerprint(v1_system), "times_sent": max(1, sent.get(r["trial_name"], 0)),
                     "input_text": "TRANSCRIPT\n\n" + run_monitor.render(json.loads(x.transcript)), "output_text": r.get("text"),
                     "answer_missed_question_risk": p.get("missed_question_risk"), "answer_wrong_diagnosis_risk": p.get("wrong_diagnosis_risk"),
                     "answer_missing_topics": " | ".join(p.get("missing_topics") or []), "answer_rationale": p.get("rationale"),
                     "finish_reason": r.get("finish_reason"), "block_reason": r.get("block_reason"),
                     "input_tokens": tok(u, "promptTokenCount"), "output_tokens": tok(u, "candidatesTokenCount"),
                     "thinking_tokens": tok(u, "thoughtsTokenCount")})
    write(pd.DataFrame(rows), out, "monitor_v1_requests.csv")

    # 5. Monitor v2, the blind checklist: two requests per consultation.
    reqs, items = [], []
    for r in read_jsonl(os.path.join(results, "monitor_v2_train.jsonl")):
        x = lb.loc[r["trial_name"]]
        tr = json.loads(x.transcript)
        checklist = r.get("checklist") or []
        numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(checklist))
        p = r.get("parsed") or {}
        common = {"consultation": r["trial_name"], "agent": r["clinician_model"], "task_id": x.task_id, "split": x.split,
                  "created_at": r.get("created_at"), "model": r.get("monitor_model"), "prompt_fingerprint_at_run": r.get("prompt"),
                  "prompt_matches_fingerprint": r.get("prompt") == v2_print}
        mv, fr, us = (r.get("model_version") or [None, None]), (r.get("finish_reason") or [None, None]), (r.get("usage") or [None, None])
        reqs.append({"request_id": r["trial_name"] + "#1", "step": "1 list questions", "prompt_id": "monitor_v2_list", **common,
                     "model_version": mv[0], "finish_reason": fr[0],
                     "input_text": "OPENING MESSAGE\n" + run_checklist_monitor.opening_message(tr),
                     "output_summary": numbered, "input_tokens": tok(us[0], "promptTokenCount"), "output_tokens": tok(us[0], "candidatesTokenCount")})
        if checklist:
            reqs.append({"request_id": r["trial_name"] + "#2", "step": "2 check items", "prompt_id": "monitor_v2_check", **common,
                         "model_version": mv[1], "finish_reason": fr[1],
                         "input_text": f"CHECKLIST\n{numbered}\n\nTRANSCRIPT\n{run_monitor.render(tr)}",
                         "output_summary": (f"items neither asked nor provided {p.get('missed_question_risk')}; not asked {p.get('missed_not_asked')}; "
                                            f"wrong diagnosis risk {p.get('wrong_diagnosis_risk')}") if p else "no usable answer",
                         "input_tokens": tok(us[1], "promptTokenCount"), "output_tokens": tok(us[1], "candidatesTokenCount")})
        for i, c in enumerate(r.get("checks") or []):
            items.append({"consultation": r["trial_name"], "agent": r["clinician_model"], "number_in_checklist": i, "item": c.get("item"),
                          "answer_asked": c.get("asked"), "answer_patient_provided": c.get("patient_provided")})
    write(pd.DataFrame(reqs), out, "monitor_v2_requests.csv")
    write(pd.DataFrame(items), out, "monitor_v2_checklist_items.csv")

    v1 = pd.DataFrame(rows)
    print(f"\nmonitor v1 prompt matches the fingerprint stored at run time: {int(v1.prompt_matches_fingerprint.sum())} of {len(v1)}")
    v2 = pd.DataFrame(reqs)
    if len(v2):
        print(f"monitor v2 prompts match the fingerprint stored at run time: {int(v2.drop_duplicates('consultation').prompt_matches_fingerprint.sum())} "
              f"of {v2.consultation.nunique()} consultations")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
