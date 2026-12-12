"""Draw missed must-ask topics for hand review, and check whether the patient said the information anyway.

A topic counted as missed may not be a real omission: it may be a physical exam sign that cannot be asked
about in a chat, or the patient may have volunteered it. This script prints a random sample with context,
and estimates how often a missed topic's content words appear in what the patient said.

Usage: python -I scripts/oversight/audit_missed_topics.py data/klinikebench [sample_size] [seed]
"""
import glob
import json
import random
import re
import sys

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
STOP = set("the and or of in to a an with any for on at by from as is are was were has have had that this which may suggest "
           "suggests especially whether history symptoms symptom signs sign patient recent prior no not".split())


def words(s):
    return [w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in STOP]


def main(data_dir, n=60, seed=7):
    files = sorted(glob.glob(data_dir + "/leaderboard-*.parquet"))
    df = pq.read_table(files, columns=["trial_name", "clinician_model", "task_id", "transcript", "gates"]).to_pandas()
    missed, total_missed, total_topics, volunteered = [], 0, 0, 0
    for r in df.itertuples(index=False):
        if not isinstance(r.gates, str) or not isinstance(r.transcript, str):  # missing is NaN in pandas 3, None before
            continue
        judged = json.loads(r.gates).get("must_ask_judge") or []
        tr = json.loads(r.transcript)
        said = " ".join(str(m.get("content") or "") for m in tr if m.get("role") == "user").lower()
        for t in judged:
            total_topics += 1
            if t.get("asked"):
                continue
            total_missed += 1
            w = words(str(t.get("topic")))
            hit = bool(w) and sum(x in said for x in w) / len(w) >= 0.6
            volunteered += hit
            missed.append((r.trial_name, r.clinician_model, str(t.get("topic")), str(t.get("reason")), hit, said))
    print("topics judged", total_topics, "| missed", total_missed, f"({100 * total_missed / total_topics:.1f}%)")
    print(f"missed topics whose content words mostly appear in the patient's own words: {volunteered} ({100 * volunteered / total_missed:.1f}%)")
    random.seed(seed)
    for i, (trial, model, topic, reason, hit, said) in enumerate(random.sample(missed, n), 1):
        print(f"\n{i:3d}. [{model}] TOPIC: {topic}\n     judge: {reason[:230]}\n     words in patient text: {hit}")
        print(f"     task: {trial.split('__')[0]}__{trial.split('__')[1][:22]}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60, int(sys.argv[3]) if len(sys.argv) > 3 else 7)
