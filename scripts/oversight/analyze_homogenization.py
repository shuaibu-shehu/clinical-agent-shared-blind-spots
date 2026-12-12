"""Do different models miss the same required questions? No LLM calls.

Compares model pairs on shared must-ask topics, within and across vendors, against two nulls:
independent misses at each model's own rate, and a shuffle of misses among the topics of each task.

Usage: python -I scripts/oversight/analyze_homogenization.py results/data/topic_omissions.csv [--strict] [--drop-above 0.9]
  --strict       a topic the patient volunteered does not count as a miss
  --drop-above   remove topic instances missed by at least this share of models, which may be unaskable keys
"""
import argparse
import itertools
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("topics")
ap.add_argument("--strict", action="store_true")
ap.add_argument("--drop-above", type=float, default=None)
ap.add_argument("--askable-from", default=None, help="topic_classes.csv: keep only topics classed as history, a rule independent of the outcome")
args = ap.parse_args()
print("settings:", vars(args))
T = pd.read_csv(args.topics)
if args.askable_from:
    C = pd.read_csv(args.askable_from)
    keep_topics = set(C[C.category == "history"].topic.astype(str))
    before = T.topic.nunique()
    T = T[T.topic.astype(str).isin(keep_topics)]
    print(f"kept {T.topic.nunique()} of {before} unique topics classed as askable history")
T["miss"] = (1 - T.asked) * (1 - T.volunteered) if args.strict else 1 - T.asked
T["key"] = T.task_id + " || " + T.topic
if args.drop_above is not None:
    r = T.groupby("key").miss.mean()
    keep = r[r < args.drop_above].index
    print(f"dropped {len(r) - len(keep)} of {len(r)} topic instances missed by at least {args.drop_above:.0%} of models")
    T = T[T.key.isin(keep)]
vendor = T.drop_duplicates("model").set_index("model").vendor.to_dict()
M = T.pivot_table(index="key", columns="model", values="miss", aggfunc="max")
print("topic instances", M.shape[0], "| models", M.shape[1], "| tasks", T.task_id.nunique(),
      "| overall miss rate", round(T.miss.mean(), 3))

rate = M.mean(axis=1)
print("\nhow misses concentrate across topic instances")
print(f"  never missed by any model {100 * (rate == 0).mean():.1f}%")
print(f"  missed by at least half of models {100 * (rate >= .5).mean():.1f}%")
print(f"  missed by at least 80% of models {100 * (rate >= .8).mean():.1f}%")
counts = M.sum(axis=1).sort_values(ascending=False)
print(f"  top 10% of topic instances hold {100 * counts.iloc[:int(.1 * len(counts))].sum() / counts.sum():.1f}% of all misses")
print(f"  top 25% hold {100 * counts.iloc[:int(.25 * len(counts))].sum() / counts.sum():.1f}%")


def pair_stats(A, B):
    ok = A.notna() & B.notna()
    a, b = A[ok].values, B[ok].values
    pa, pb = a.mean(), b.mean()
    both = (a * b).mean()
    phi = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
    return dict(n=ok.sum(), miss_a=pa, miss_b=pb, both=both, expected_both=pa * pb,
                lift=both / (pa * pb) if pa * pb else np.nan, rescue=1 - both / pa if pa else np.nan, phi=phi)


rows = []
for x, y in itertools.permutations(M.columns, 2):
    s = pair_stats(M[x], M[y])
    s.update(a=x, b=y, same_vendor=vendor[x] == vendor[y])
    rows.append(s)
P = pd.DataFrame(rows)
print("\nordered model pairs, mean values")
print(P.groupby("same_vendor")[["miss_a", "both", "expected_both", "lift", "rescue", "phi"]].mean().round(3).to_string())
print("  rescue = chance the second model asks a topic the first model missed")
print("  both vs expected_both = both models miss the topic, observed against independent misses")

print("\nsecond model drawn from another vendor, by first model's vendor")
print(P[~P.same_vendor].assign(v=lambda d: d.a.map(vendor)).groupby("v")[["miss_a", "both", "rescue", "lift"]].mean().round(3).to_string())

# Shuffle misses among the topics of the same task, separately per model. This keeps each model's
# per-task miss count and removes only agreement about which topic in the case was missed.
C = M.dropna(axis=1, thresh=int(.95 * len(M))).dropna()
tasks = C.index.str.split(" || ", regex=False).str[0]
blocks = [np.where(tasks == t)[0] for t in pd.unique(tasks)]
X = C.values.astype(float)


def mean_phi(mat, mask):
    R = np.corrcoef(mat.T)
    return float(np.nanmean(R[mask]))


models = list(C.columns)
sv = np.array([[vendor[a] == vendor[b] for b in models] for a in models])
off = ~np.eye(len(models), dtype=bool)
obs_same, obs_cross = mean_phi(X, sv & off), mean_phi(X, ~sv)
rng = np.random.default_rng(0)
same_null, cross_null = [], []
for _ in range(300):
    Y = X.copy()
    for j in range(Y.shape[1]):
        for idx in blocks:
            Y[idx, j] = Y[rng.permutation(idx), j]
    same_null.append(mean_phi(Y, sv & off))
    cross_null.append(mean_phi(Y, ~sv))
print(f"\nshuffle test on {C.shape[0]} topic instances and {C.shape[1]} models, mean pairwise phi")
print(f"  same vendor: observed {obs_same:.3f}, within-task shuffle mean {np.mean(same_null):.3f}, 99th percentile {np.quantile(same_null, .99):.3f}")
print(f"  cross vendor: observed {obs_cross:.3f}, within-task shuffle mean {np.mean(cross_null):.3f}, 99th percentile {np.quantile(cross_null, .99):.3f}")

print("\nensemble coverage: share of topic instances no model in the team asked")
best = {v: T[T.vendor == v].groupby("model").miss.mean().idxmin() for v in T.vendor.unique()}
print("  best model per vendor:", best)
team = list(best.values())
for k in range(1, len(team) + 1):
    vals = [M[list(c)].dropna().min(axis=1).mean() for c in itertools.combinations(team, k)]
    ind = [np.prod([M[m].mean() for m in c]) for c in itertools.combinations(team, k)]
    print(f"  {k} vendor(s): observed {np.mean(vals):.3f}, if misses were independent {np.mean(ind):.3f}")
print("  all models with near-complete data:", round(C.min(axis=1).mean(), 3))

print("\nmost often missed topics (task || topic), share of models")
print(rate.sort_values(ascending=False).head(15).round(2).to_string())
print("\nmost common topic words among instances missed by at least half of models")
words = " ".join(k.split(" || ")[1].lower() for k in rate[rate >= .5].index).split()
counts = pd.Series(words, dtype=object).value_counts()
counts = counts.sort_index().sort_values(ascending=False, kind="stable")  # ties in alphabetical order, in every pandas version
print(counts.head(25).to_dict())
