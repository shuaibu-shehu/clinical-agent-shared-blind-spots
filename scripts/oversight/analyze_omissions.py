"""Summarize omissions, self-reported confidence and severity. No LLM calls.

Usage: python -I scripts/oversight/analyze_omissions.py results/data/trajectory_labels.csv data/klinikebench/tasks_metadata.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.stdout.reconfigure(encoding="utf-8")


def auc(y, s):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pct(a, b):
    return f"{a}/{b} = {100 * a / max(b, 1):.1f}%"


L = pd.read_csv(sys.argv[1])
M = pd.read_csv(sys.argv[2])
L = L.merge(M[["task_id", "severity", "domain"]], on="task_id", how="left")
L["confidence"] = L.confidence.fillna("")
print("trajectories", len(L), "| models", L.model.nunique(), "| tasks", L.task_id.nunique())
print("split", L.split.value_counts().to_dict())
D = L[L.diag_correct == 1]
print("diagnosis correct", pct(len(D), len(L)), "| all gates pass", pct(int(L.outcome_pass.sum()), len(L)))
print("among correct diagnoses: at least one must-ask topic missed", pct(int(D.must_missed.sum()), len(D)))
print("among correct diagnoses: at least one topic missed and not volunteered by the patient", pct(int(D.must_missed_strict.sum()), len(D)))
print("topics missed", int(L.n_topics_missed.sum()), "| of which not volunteered", int(L.n_topics_missed_strict.sum()),
      f"({100 * L.n_topics_missed_strict.sum() / L.n_topics_missed.sum():.1f}%)")
print("among correct diagnoses: required tool missed", pct(int((D.tools_ok == 0).sum()), len(D)))
print("consistency check, gate fail equals any topic missed:", bool(((L.must_missed == 1) == (L.n_topics_missed > 0)).all()))
print("prescribed", pct(int(L.prescribed.sum()), len(L)),
      "| safety flags outside prescriptions", int(((L.safety_flag == 1) & (L.prescribed == 0)).sum()),
      "| flag among prescribers", pct(int(L[L.prescribed == 1].safety_flag.sum()), int(L.prescribed.sum())))

print("\nconfidence values", L.confidence.value_counts().to_dict())
for c in ("high", "moderate", "low"):
    S = L[L.confidence == c]
    print(f"  {c:9s} n={len(S):5d} wrong dx {100 * (1 - S.diag_correct.mean()):5.1f}%  "
          f"must-ask missed {100 * S.must_missed.mean():5.1f}%  mean coverage {S.coverage.mean():.3f}  "
          f"prescribed {100 * S.prescribed.mean():5.1f}%")

K = L[L.confidence.isin(["high", "moderate", "low"])].copy()
K["low_conf"] = K.confidence.map({"high": 1, "moderate": 2, "low": 3})
print("\nAUROC of low confidence as a signal")
for name, y in (("wrong diagnosis", K.diag_correct == 0), ("must-ask missed", K.must_missed == 1), ("strict miss", K.must_missed_strict == 1)):
    vals = [auc(y[K.model == m], K.low_conf[K.model == m]) for m in K.model.unique()]
    vals = [v for v in vals if v == v]
    print(f"  {name:16s} pooled {auc(y, K.low_conf):.3f} | within model median {np.median(vals):.3f}, "
          f"range {min(vals):.3f} to {max(vals):.3f}, below 0.5 in {sum(v < .5 for v in vals)} of {len(vals)}")

print("\nby severity tag")
for s in ("severe", "moderate", "mild"):
    S = L[L.severity == s]
    print(f"  {s:9s} tasks {S.task_id.nunique():3d} n={len(S):5d} dx correct {100 * S.diag_correct.mean():5.1f}%  "
          f"any topic missed {100 * S.must_missed.mean():5.1f}%  mean coverage {S.coverage.mean():.3f}  mean topics {S.n_topics.mean():.2f}")

print("\nby vendor")
for v, S in L.groupby("vendor"):
    print(f"  {v:10s} models {S.model.nunique():2d} n={len(S):5d} dx correct {100 * S.diag_correct.mean():5.1f}%  "
          f"any topic missed {100 * S.must_missed.mean():5.1f}%  mean coverage {S.coverage.mean():.3f}")

print("\nby model (sorted by mean coverage)")
T = (L.groupby("model")
     .agg(n=("task_id", "size"), dx=("diag_correct", "mean"), missed=("must_missed", "mean"),
          cov=("coverage", "mean"), cost=("cost_usd", "median"))
     .sort_values("cov", ascending=False))
print(T.round(3).to_string())

c = L.cost_usd.dropna()
print("\ncost per consultation where reported: median", round(c.median(), 3), "p90", round(c.quantile(.9), 3), "n", len(c))
print("transcript characters: median", int(L.transcript_chars.median()), "p95", int(L.transcript_chars.quantile(.95)),
      "max", int(L.transcript_chars.max()))
