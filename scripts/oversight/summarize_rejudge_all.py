"""Compare three definitions of a missed topic on the same consultations re-judged by rejudge_all_topics.py. No LLM calls.

  original judge (strict rule): not asked, per KlinikeBench's judge, and not flagged as volunteered in its reason
  second judge (asked only):   not asked, per the second judge
  information gap:             not asked and not provided by the patient, per the second judge

Usage: python -I scripts/oversight/summarize_rejudge_all.py results/data results/data/trajectory_labels.csv
Reads rejudge_all_topics_*.csv from the folder (written by rejudge_all_topics.py --export).
"""
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
folder, labels = sys.argv[1], sys.argv[2]
O = pd.read_csv(os.path.join(folder, "rejudge_all_topics_original_judge.csv"))
S = pd.read_csv(os.path.join(folder, "rejudge_all_topics_second_judge.csv"))
G = pd.read_csv(os.path.join(folder, "rejudge_all_topics_second_judge_information_gap.csv"))
L = pd.read_csv(labels)[["trial_name", "diag_correct"]]

defs = {
    "original judge, strict rule": (1 - O.asked) * (1 - O.volunteered),
    "original judge, benchmark rule": 1 - O.asked,
    "second judge, not asked": 1 - S.asked,
    "second judge, information gap": (1 - G.asked) * (1 - G.volunteered),
}
print(f"consultations {O.trial_name.nunique()} | agents {O.model.nunique()} | tasks {O.task_id.nunique()} | topic decisions {len(O)}")
rows = []
for name, miss in defs.items():
    per = O.assign(m=miss.values).groupby("trial_name").m.max().rename("any").reset_index().merge(L, on="trial_name")
    rows.append({"definition": name, "topic_miss_rate": miss.mean(), "consultations_with_a_miss": per["any"].mean(),
                 "correct_diagnosis_with_a_miss": per[per.diag_correct == 1]["any"].mean()})
print(pd.DataFrame(rows).set_index("definition").round(3).to_string())

print("\nagreement between definitions, topic by topic")
names = list(defs)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = defs[names[i]], defs[names[j]]
        print(f"  {names[i]:32s} vs {names[j]:32s} agree {(a == b).mean():.3f}")
og = defs["original judge, strict rule"]
ig = defs["second judge, information gap"]
print(f"\nof the original judge's strict misses, the second judge calls an information gap: {ig[og == 1].mean():.3f}")
print(f"of the second judge's information gaps, the original judge calls a strict miss: {og[ig == 1].mean():.3f}")
