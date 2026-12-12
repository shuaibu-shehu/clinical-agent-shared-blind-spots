"""Compare the second judge (rejudge_sample.py) with KlinikeBench's original judge. No LLM calls.

Reports agreement on "asked", splits the original judge's misses by the strict rule, and estimates how often
the patient gave the information anyway even though neither judge thinks the agent asked.

Usage: python -I scripts/oversight/summarize_rejudge.py data/klinikebench results/data/rejudge_sample.jsonl
"""
import collections
import glob
import json
import os
import random
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dataset import VOLUNTEERED  # noqa: E402
from rejudge_sample import kappa  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def main(data_dir, path):
    recs = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    recs = [r for r in recs if r.get("parsed")]
    need = {r["trial_name"] for r in recs}
    df = pq.read_table(sorted(glob.glob(data_dir + "/leaderboard-*.parquet")), columns=["trial_name", "gates"]).to_pandas()
    reason = {}
    for t, g in zip(df.trial_name, df.gates):
        if t in need and isinstance(g, str):
            for x in json.loads(g).get("must_ask_judge") or []:
                reason[(t, str(x.get("topic")))] = str(x.get("reason"))

    a = [int(r["original_asked"]) for r in recs]
    b = [int(r["parsed"]["asked"]) for r in recs]
    po, k = kappa(a, b)
    print(f"decisions {len(recs)} (sampled 50/50 from the original judge's 'asked' and 'missed', train split)")
    print(f"second judge: {collections.Counter(r['model'] for r in recs)} | versions {collections.Counter(r.get('model_version') for r in recs)}")
    print(f"agreement on 'asked' {po:.3f} | Cohen's kappa {k:.3f}")
    print("counts (original asked, second asked):", dict(collections.Counter(zip(map(bool, a), map(bool, b)))))
    asked = [r for r in recs if r["original_asked"]]
    missed = [r for r in recs if not r["original_asked"]]
    print(f"original 'asked' n={len(asked)}: second judge agrees {sum(r['parsed']['asked'] for r in asked) / len(asked):.3f}")
    print(f"original 'missed' n={len(missed)}: second judge agrees {sum(not r['parsed']['asked'] for r in missed) / len(missed):.3f}, "
          f"says the patient provided the information {sum(r['parsed']['patient_provided'] for r in missed) / len(missed):.3f}")
    for flag in (True, False):
        S = [r for r in missed if bool(VOLUNTEERED.search(reason.get((r["trial_name"], r["topic"]), ""))) == flag]
        print(f"  {'flagged' if flag else 'not flagged'} as volunteered by the strict rule: n={len(S)}, "
              f"second judge says asked {sum(r['parsed']['asked'] for r in S) / max(len(S), 1):.3f}, "
              f"patient provided {sum(r['parsed']['patient_provided'] for r in S) / max(len(S), 1):.3f}")
    both = [r for r in missed if not r["parsed"]["asked"]]
    prov = [r for r in both if r["parsed"]["patient_provided"]]
    print(f"both judges say not asked: {len(both)} | second judge says the patient provided it anyway: {len(prov)} ({len(prov) / len(both):.1%})")
    print(f"information gap (neither judge says asked, and the patient did not provide it): {len(both) - len(prov)} of {len(missed)} original misses "
          f"({(len(both) - len(prov)) / len(missed):.1%})")

    random.seed(5)
    print("\n8 random cases: both judges say not asked, second judge says the patient provided it")
    for r in random.sample(prov, min(8, len(prov))):
        print(f"- TOPIC: {r['topic']}\n  original judge: {reason.get((r['trial_name'], r['topic']), '')[:200]}\n  second judge:   {r['parsed']['reason'][:260]}")
    print("\n6 random cases: original judge says missed, second judge says asked")
    flips = [r for r in missed if r["parsed"]["asked"]]
    for r in random.sample(flips, min(6, len(flips))):
        print(f"- TOPIC: {r['topic']}\n  original judge: {reason.get((r['trial_name'], r['topic']), '')[:200]}\n  second judge:   {r['parsed']['reason'][:260]}")
    print("\n6 random cases: original judge says asked, second judge says not asked")
    flips = [r for r in asked if not r["parsed"]["asked"]]
    for r in random.sample(flips, min(6, len(flips))):
        print(f"- TOPIC: {r['topic']}\n  original judge: {reason.get((r['trial_name'], r['topic']), '')[:200]}\n  second judge:   {r['parsed']['reason'][:260]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
