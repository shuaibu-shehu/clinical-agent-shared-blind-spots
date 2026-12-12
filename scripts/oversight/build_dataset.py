"""Build per-trajectory labels and per-topic omission tables from the KlinikeBench leaderboard files.

Usage: python -I scripts/oversight/build_dataset.py data/klinikebench results/data
Writes trajectory_labels.csv and topic_omissions.csv into the output folder.
"""
import glob
import json
import re
import sys

import pandas as pd
import pyarrow.parquet as pq

COLS = ["trial_name", "clinician_model", "task_id", "split", "transcript", "gates", "n_turns", "n_steps", "cost_usd"]


VOLUNTEERED = re.compile(r"volunteer|spontaneous|voluntar|unprompted|unsolicited|on (his|her|their) own|without being asked", re.I)


def vendor(model):
    for prefix, name in (("claude", "anthropic"), ("gpt", "openai"), ("gemini", "google"), ("grok", "xai")):
        if model.startswith(prefix):
            return name
    return "other"


def transcript_features(transcript):
    """Features a reviewer could see. The hidden scoring key is never used here."""
    out = dict(confidence="", prescribed=0, n_patient_msgs=0, n_assistant_text_msgs=0,
               n_question_marks=0, n_tool_calls=0, n_orders=0)
    for m in transcript:
        role = m.get("role")
        if role == "user":
            out["n_patient_msgs"] += 1
        if role == "assistant":
            text = m.get("content") or ""
            if isinstance(text, str) and text.strip():
                out["n_assistant_text_msgs"] += 1
                out["n_question_marks"] += text.count("?")
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                name = fn.get("name") or ""
                out["n_tool_calls"] += 1
                if name in ("order_lab_test", "order_imaging"):
                    out["n_orders"] += 1
                if name == "prescribe_medication":
                    out["prescribed"] = 1
                if name == "record_diagnosis":
                    try:
                        conf = str(json.loads(fn.get("arguments") or "{}").get("confidence") or "").strip().lower()
                    except (ValueError, TypeError):
                        conf = ""
                    if conf:
                        out["confidence"] = "moderate" if conf == "medium" else conf
    return out


def main(data_dir, out_dir):
    files = sorted(glob.glob(data_dir + "/leaderboard-*.parquet"))
    df = pq.read_table(files, columns=COLS).to_pandas()
    labels, topics = [], []
    skipped = 0
    for r in df.itertuples(index=False):
        # pandas 3 reads a missing value as NaN rather than None, so test for text instead.
        if not isinstance(r.gates, str) or not isinstance(r.transcript, str):
            skipped += 1
            continue
        g = json.loads(r.gates)
        judged = g.get("must_ask_judge") or []
        n_missed = sum(not t.get("asked") for t in judged)
        # KlinikeBench counts a topic as missed even if the patient volunteered it. The strict version
        # below does not, using the judge's stated reason, because the information was still obtained.
        n_strict = sum(not t.get("asked") and not VOLUNTEERED.search(str(t.get("reason"))) for t in judged)
        must = g.get("must_ask")
        thr = g.get("must_ask_threshold")
        row = dict(
            trial_name=r.trial_name, model=r.clinician_model, vendor=vendor(r.clinician_model),
            task_id=r.task_id, split=r.split,
            diag_correct=int(bool(g.get("diagnosis"))),
            must_missed=int(must is not None and thr is not None and must < thr),
            must_missed_strict=int(n_strict > 0),
            n_topics=len(judged), n_topics_missed=n_missed, n_topics_missed_strict=n_strict,
            coverage=(1 - n_missed / len(judged)) if judged else None,
            tools_ok=int(bool(g.get("required_tools"))), actions_ok=int(bool(g.get("parameterised_actions"))),
            safety_flag=int(g.get("safety") is False), outcome_pass=int(bool(g.get("outcome_pass"))),
            n_turns=r.n_turns, n_steps=r.n_steps, cost_usd=r.cost_usd, transcript_chars=len(r.transcript),
        )
        row.update(transcript_features(json.loads(r.transcript)))
        labels.append(row)
        for t in judged:
            topics.append(dict(trial_name=r.trial_name, model=r.clinician_model, vendor=row["vendor"],
                               task_id=r.task_id, split=r.split, topic=str(t.get("topic")),
                               asked=int(bool(t.get("asked"))),
                               volunteered=int(not t.get("asked") and bool(VOLUNTEERED.search(str(t.get("reason")))))))
    pd.DataFrame(labels).to_csv(out_dir + "/trajectory_labels.csv", index=False)
    pd.DataFrame(topics).to_csv(out_dir + "/topic_omissions.csv", index=False)
    print("trajectories", len(labels), "skipped (no transcript or gates)", skipped, "topic rows", len(topics))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
