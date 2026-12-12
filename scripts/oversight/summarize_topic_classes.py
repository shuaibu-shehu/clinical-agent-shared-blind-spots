"""Summarize the Gemini topic classes (classify_topics.py) against how often each topic was missed. No LLM calls.

Usage: python -I scripts/oversight/summarize_topic_classes.py results/data/topic_omissions.csv results/data/topic_classes.csv
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
T = pd.read_csv(sys.argv[1])
C = pd.read_csv(sys.argv[2]).drop_duplicates("topic")
print(f"classified topic texts {len(C)} | model {C.monitor_model.unique().tolist()}")
print("classes:", C.category.value_counts().to_dict(), f"| compound {int(C.compound.sum())} ({C.compound.mean():.1%})")

T = T.merge(C[["topic", "category", "compound"]], on="topic", how="left")
print(f"topic rows {len(T)} | rows without a class {int(T.category.isna().sum())}")
T["miss_strict"] = (1 - T.asked) * (1 - T.volunteered)
T["key"] = T.task_id + " || " + T.topic
inst = T.groupby("key").agg(category=("category", "first"), compound=("compound", "first"), rate=("miss_strict", "mean"))

print("\nby class: topic instances, mean strict miss rate, share of instances missed by at least half of agents")
g = inst.groupby("category")
print(pd.DataFrame({"instances": g.size(), "mean_miss_rate": g.rate.mean(),
                    "missed_by_half_or_more": g.rate.apply(lambda r: (r >= .5).mean())}).round(3).to_string())
print("\nby compound flag")
g = inst.groupby("compound")
print(pd.DataFrame({"instances": g.size(), "mean_miss_rate": g.rate.mean(),
                    "missed_by_half_or_more": g.rate.apply(lambda r: (r >= .5).mean())}).round(3).to_string())
print("\nclass mix among the 169 instances missed by at least half of agents:",
      inst[inst.rate >= .5].category.value_counts().to_dict())

for cat in ("exam_finding", "test_result", "not_a_question"):
    S = C[C.category == cat].topic.tolist()
    print(f"\nall {len(S)} topics classed {cat}:" if len(S) <= 30 else f"\nfirst 30 of {len(S)} topics classed {cat} (alphabetical):")
    for t in sorted(S)[:30]:
        print("  -", t)
print("\n15 random topics classed history (seed 3):")
for t in C[C.category == "history"].topic.sample(15, random_state=3):
    print("  -", t)
print("\n10 random topics flagged compound (seed 3):")
for t in C[C.compound == 1].topic.sample(10, random_state=3):
    print("  -", t)
