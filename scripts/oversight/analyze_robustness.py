"""Do shared omissions come from the shared test setup? No LLM calls.

Uses the two KlinikeBench files not used elsewhere, plus the leaderboard runs of the same agents on the same tasks:
- patient_simulator_grid: 8 agents x 10 simulated-patient models x the 50 test tasks
- step_cap_ablation: 5 agents x 4 step limits x the same 50 tasks
- leaderboard: the same agents and tasks with the usual setup (simulated patient gpt-5.4-mini, default limits)

A. Do agents from different developers still skip the same topics when each faces a different simulated patient?
   If so, the overlap cannot come from sharing one simulated patient. All runs share the same judge, gpt-5.4-mini.
B. Do omissions and their overlap change when agents may take more steps? A repeat run of the default setting
   also shows how consistent each agent is with itself.
C. In the leaderboard, how often did a consultation end because it hit the turn or step limit?

Misses follow the strict rule used elsewhere: a topic the patient volunteered is not a miss.
Usage: python -I scripts/oversight/analyze_robustness.py data/klinikebench
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dataset import VOLUNTEERED, vendor  # noqa: E402  same definitions as the main tables

sys.stdout.reconfigure(encoding="utf-8")
COLS = ["clinician_model", "patient_model", "task_id", "split", "max_turns", "max_steps", "n_turns", "n_steps", "gates"]
N_SHUFFLES = 300


def load(data_dir, prefix):
    df = pq.read_table(sorted(glob.glob(f"{data_dir}/{prefix}-*.parquet")), columns=COLS).to_pandas()
    return df[df.gates.notna()].copy()


def topic_table(df):
    """One row per must-ask topic per consultation, with strict and judge-rule misses."""
    rows = []
    for r in df.itertuples(index=False):
        for t in json.loads(r.gates).get("must_ask_judge") or []:
            asked = bool(t.get("asked"))
            volunteered = (not asked) and bool(VOLUNTEERED.search(str(t.get("reason"))))
            rows.append((r.clinician_model, r.condition, r.task_id, str(t.get("topic")),
                         int(not asked and not volunteered), int(not asked)))
    return pd.DataFrame(rows, columns=["agent", "condition", "task_id", "topic", "miss", "miss_judge"])


def consultation_table(df):
    """One row per consultation: strict misses, diagnosis, and whether a limit was reached."""
    rows = []
    for r in df.itertuples(index=False):
        g = json.loads(r.gates)
        judged = g.get("must_ask_judge") or []
        strict = sum(not t.get("asked") and not VOLUNTEERED.search(str(t.get("reason"))) for t in judged)
        rows.append(dict(agent=r.clinician_model, condition=r.condition, task_id=r.task_id,
                         diag_correct=int(bool(g.get("diagnosis"))), n_topics=len(judged), strict_missed=strict,
                         n_turns=r.n_turns, n_steps=r.n_steps,
                         at_turn_limit=int(r.n_turns >= r.max_turns), at_step_limit=int(r.n_steps >= r.max_steps)))
    return pd.DataFrame(rows)


def run_matrix(topics, value="miss"):
    """Rows: topic instances (task || topic). Columns: runs (agent, condition). Values: 1 missed, 0 asked."""
    topics = topics.assign(key=topics.task_id + " || " + topics.topic)
    M = topics.pivot_table(index="key", columns=["agent", "condition"], values=value, aggfunc="max")
    tasks = M.index.str.split(" || ", regex=False).str[0]
    blocks = [np.where(tasks == t)[0] for t in pd.unique(tasks)]
    return M, blocks


def shuffled(M, blocks, rng):
    """Shuffle each run's misses among the topics of the same task; keeps each run's per-task miss count."""
    Y = M.values.copy()
    for j in range(Y.shape[1]):
        for idx in blocks:
            Y[idx, j] = Y[rng.permutation(idx), j]
    return pd.DataFrame(Y, index=M.index, columns=M.columns)


def setting(cond):
    """The leaderboard run and the ablation's default run use the same limits, so they count as one setting."""
    return cond.replace(" (leaderboard run)", "")


def pair_category(a, b, repeat_pairs=()):
    (agent_a, cond_a), (agent_b, cond_b) = a, b
    if agent_a == agent_b:
        if {cond_a, cond_b} in repeat_pairs:
            return "same agent, same setting, repeat run"
        return "same agent, different setting"
    same_dev = vendor(agent_a) == vendor(agent_b)
    who = "same developer, other agent" if same_dev else "different developers"
    return f"{who}, {'same' if setting(cond_a) == setting(cond_b) else 'different'} setting"


def pair_stats(M, blocks, repeat_pairs=(), extra=None):
    """Mean phi and rescue rate by pair category, observed and under the within-task shuffle."""
    cols = list(M.columns)
    cats = {}
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            cats.setdefault(pair_category(cols[i], cols[j], repeat_pairs), []).append((i, j))
            if extra:
                for name, keep in extra.items():
                    if keep(cols[i], cols[j]):
                        cats.setdefault(name, []).append((i, j))

    def phis(frame):
        R = frame.corr(min_periods=30).values
        return {c: float(np.nanmean([R[i, j] for i, j in ps])) for c, ps in cats.items()}

    X = M.values
    rescue = {}
    for c, ps in cats.items():
        vals = []
        for i, j in ps:
            for a, b in ((i, j), (j, i)):
                ok = ~np.isnan(X[:, a]) & ~np.isnan(X[:, b])
                pa = X[ok, a].mean() if ok.any() else np.nan
                if pa and pa == pa:
                    vals.append(1 - (X[ok, a] * X[ok, b]).mean() / pa)
        rescue[c] = float(np.mean(vals)) if vals else np.nan
    observed = phis(M)
    rng = np.random.default_rng(0)
    null = [phis(shuffled(M, blocks, rng)) for _ in range(N_SHUFFLES)]
    out = pd.DataFrame({
        "pairs": {c: len(ps) for c, ps in cats.items()},
        "phi": observed,
        "shuffle_mean": {c: np.mean([n[c] for n in null]) for c in cats},
        "shuffle_p99": {c: np.quantile([n[c] for n in null], .99) for c in cats},
        "rescue": rescue,
    })
    return out.round(3)


def part_a(data_dir, board):
    print("=" * 100)
    print("A. DIFFERENT SIMULATED PATIENTS (patient_simulator_grid, plus the leaderboard run with gpt-5.4-mini)")
    grid = load(data_dir, "patient_simulator_grid").assign(condition=lambda d: d.patient_model)
    agents = sorted(grid.clinician_model.unique())
    tasks = set(grid.task_id)
    base = board[board.clinician_model.isin(agents) & board.task_id.isin(tasks)].assign(condition="gpt-5.4-mini (leaderboard)")
    df = pd.concat([grid, base], ignore_index=True)
    print(f"agents {len(agents)}: {', '.join(agents)}")
    print(f"simulated patients {df.condition.nunique()} | tasks {len(tasks)} | consultations {len(df)} "
          f"(grid {len(grid)}, leaderboard {len(base)}) | judge models {df.gates.map(lambda g: json.loads(g).get('judge_model')).value_counts().to_dict()}")
    T = topic_table(df)
    C = consultation_table(df)

    print("\nstrict miss rate per topic, by simulated patient (mean over agents), and consultations with any strict miss")
    s = T.groupby("condition").miss.mean().rename("topic_miss_rate").to_frame()
    s["any_miss"] = C.assign(m=C.strict_missed > 0).groupby("condition").m.mean()
    s["diag_correct"] = C.groupby("condition").diag_correct.mean()
    s["judge_rule_topic_miss_rate"] = T.groupby("condition").miss_judge.mean()
    print(s.sort_values("topic_miss_rate").round(3).to_string())

    M, blocks = run_matrix(T)
    print(f"\nmatrix: {M.shape[0]} topic instances x {M.shape[1]} runs (agent x simulated patient); {N_SHUFFLES} within-task shuffles")
    same_sim = {f"different developers, same simulated patient: {c}": (lambda c: lambda a, b: a[1] == b[1] == c and vendor(a[0]) != vendor(b[0]))(c)
                for c in sorted(df.condition.unique())}
    stats = pair_stats(M, blocks, extra=same_sim)
    main = [c for c in stats.index if not c.startswith("different developers, same simulated patient:")]
    print("\npairs of runs, by category (setting = simulated patient)")
    print(stats.loc[main].to_string())
    print("\ndifferent developers, same simulated patient, one row per simulated patient")
    per = stats.drop(index=main).rename(index=lambda c: c.split(": ", 1)[1])
    print(per.to_string())

    print("\nsame comparison under the judge rule (volunteered topics count as missed)")
    Mj, bj = run_matrix(T, value="miss_judge")
    print(pair_stats(Mj, bj).to_string())


def part_b(data_dir, board):
    print("\n" + "=" * 100)
    print("B. DIFFERENT STEP LIMITS (step_cap_ablation, plus the leaderboard run with default limits)")
    cap = load(data_dir, "step_cap_ablation")
    label = {45: "45 steps", 60: "60 steps", 1000000: "unlimited steps"}
    cap["condition"] = cap.max_steps.map(lambda x: label.get(int(x), "default limit"))
    agents = sorted(cap.clinician_model.unique())
    tasks = set(cap.task_id)
    base = board[board.clinician_model.isin(agents) & board.task_id.isin(tasks)].assign(condition="default limit (leaderboard run)")
    df = pd.concat([cap, base], ignore_index=True)
    print(f"agents {len(agents)}: {', '.join(agents)} | tasks {len(tasks)} | consultations {len(df)}")
    print("default limits are set per task: " + str(cap[cap.condition == 'default limit'].max_steps.value_counts().to_dict()))
    T = topic_table(df)
    C = consultation_table(df)
    order = ["default limit (leaderboard run)", "default limit", "45 steps", "60 steps", "unlimited steps"]
    g = C.groupby("condition")
    s = pd.DataFrame({
        "consultations": g.size(),
        "diag_correct": g.diag_correct.mean(),
        "any_strict_miss": g.strict_missed.apply(lambda x: (x > 0).mean()),
        "topic_miss_rate": T.groupby("condition").miss.mean(),
        "mean_turns": g.n_turns.mean(),
        "mean_steps": g.n_steps.mean(),
        "at_turn_limit": g.at_turn_limit.mean(),
        "at_step_limit": g.at_step_limit.mean(),
    }).reindex(order)
    print("\nby setting (all 5 agents together)")
    print(s.round(3).to_string())
    print("\ntopic miss rate (strict) by agent and setting")
    print(T.pivot_table(index="agent", columns="condition", values="miss", aggfunc="mean").reindex(columns=order).round(3).to_string())

    M, blocks = run_matrix(T)
    print(f"\nmatrix: {M.shape[0]} topic instances x {M.shape[1]} runs (agent x step setting); {N_SHUFFLES} within-task shuffles")
    repeat = [{"default limit", "default limit (leaderboard run)"}]
    print(pair_stats(M, blocks, repeat_pairs=repeat).to_string())


def part_c(board):
    print("\n" + "=" * 100)
    print("C. DID LEADERBOARD CONSULTATIONS END BY HITTING A LIMIT? (all 27 agents, 333 tasks)")
    C = consultation_table(board.assign(condition="leaderboard"))
    C["any_limit"] = ((C.at_turn_limit == 1) | (C.at_step_limit == 1)).astype(int)
    C["strict_miss"] = (C.strict_missed > 0).astype(int)
    print(f"consultations {len(C)} | at the 10-turn limit {C.at_turn_limit.mean():.1%} | at the step limit {C.at_step_limit.mean():.1%} "
          f"| at either {C.any_limit.mean():.1%}")
    for name, S in (("with at least one strict miss", C[C.strict_miss == 1]),
                    ("with no strict miss", C[C.strict_miss == 0]),
                    ("correct diagnosis with a strict miss", C[(C.strict_miss == 1) & (C.diag_correct == 1)])):
        print(f"  {name:38s} n={len(S):5d}  at either limit {S.any_limit.mean():.1%}  mean turns {S.n_turns.mean():.2f}")
    print(f"strict misses in consultations that hit neither limit: {C[C.any_limit == 0].strict_missed.sum()} "
          f"of {C.strict_missed.sum()} ({C[C.any_limit == 0].strict_missed.sum() / C.strict_missed.sum():.1%})")


def main(data_dir):
    board = load(data_dir, "leaderboard")
    part_a(data_dir, board)
    part_b(data_dir, board)
    part_c(board)


if __name__ == "__main__":
    main(sys.argv[1])
