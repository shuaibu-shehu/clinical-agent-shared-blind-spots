# Shared blind spots in clinical AI agents

Clinical AI agents are usually graded one at a time, mostly on whether the final diagnosis is right. This project looks at what that grading misses. Do agents skip questions a clinician would ask? Do agents from different developers skip the *same* ones? And can we tell which consultations a human should check?

It uses public records from [KlinikeBench](https://arxiv.org/abs/2609.38480), where AI agents interview simulated patients. For each case, the clinician who wrote it listed the history topics an agent must ask about.

**This experiment is still in progress.**

## Key findings

**1. A right diagnosis often comes with skipped questions.**
Across 8,897 consultations by 27 agents from 4 developers, the diagnosis was right 83.7% of the time. But 44.0% of those correct consultations skipped at least one required topic that the patient also never mentioned. The KlinikeBench authors already note that "correct" does not mean "complete". The findings below are what this project adds.

**2. The agent's confidence does not warn about it.**
When agents said they were highly confident, they were wrong less often, but they skipped *more* questions.

![Higher confidence means fewer wrong diagnoses, but not fewer skipped questions](figures/confidence_vs_omissions.png)

**3. Agents from different developers skip the same questions.**
When one agent skips a topic, an agent from another developer asks it only 51% of the time. Take a team of the best agent from each developer: all four still skip 2.8% of required topics, where unrelated mistakes would leave almost none. So a second model from another company is a weaker safety net than its individual score suggests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/team_coverage_dark.png">
  <img alt="Teams of agents from 1 to 4 developers leave 14.1%, 6.1%, 3.8% and 2.8% of required topics unasked, against 14.1%, 1.9%, 0.2% and under 0.05% if their misses were independent" src="figures/team_coverage_light.png">
</picture>

**4. The overlap is not a side effect of the test setup.**
It stays well above chance in every check:

- keeping only ordinary history questions;
- removing the topics that most agents miss;
- giving agents different simulated patients;
- re-judging with a second LLM judge.

Allowing more steps did not consistently reduce skipped topics.

**5. "Didn't ask" is scored the same as "didn't find out".**
Simulated patients often volunteer what the agent didn't ask. On 20 re-judged cases, 44.3% of correct consultations skipped a required topic, but only 17.6% were actually missing the information. The real gaps still overlap between developers. A few required items can't be asked in a chat at all, such as examination findings like "Rovsing sign positive".

**6. Choosing which consultations a human should check.**
The best cheap signal for skipped questions was how few questions the agent asked, and even that is weak. Low confidence was a better signal for wrong diagnoses. An LLM reviewer did only slightly better than counting questions on training cases. Its test on held-out cases is still running.

### The numbers

The AUROC column measures how well a signal ranks problem consultations first: 0.5 is chance, 1 is perfect. Each result file is explained in [results/README.md](results/README.md).

| Finding                                                               | Result                                         | Comparison                                                                          | File in `results/`                         |
| --------------------------------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------- | -------------------------------------------- |
| Correct diagnoses with a skipped required topic                       | 44.0% of 7,447                                 | 46.8% by the benchmark's own rule, which also counts topics the patient volunteered | `1_skipped_questions.txt`                  |
| Wrong diagnosis, by stated confidence                                 | 11.6% when "high"                              | 24.1% when "moderate"                                                               | `1_skipped_questions.txt`                  |
| Skipped topics (benchmark's rule), by stated confidence               | 51.7% when "high"                              | 40.7% when "moderate"                                                               | `1_skipped_questions.txt`                  |
| Overlap of misses between developers (phi)                            | 0.366                                          | 0.127 expected by chance                                                            | `2_shared_blind_spots.txt`                 |
| Another developer's agent asks a skipped topic                        | 51%                                            | 47% within the same developer                                                       | `2_shared_blind_spots.txt`                 |
| Topics no agent in a 4-developer team asked                           | 2.8%                                           | under 0.05% if misses were independent                                              | `2_shared_blind_spots.txt`                 |
| Overlap, history questions only                                       | 0.342                                          | 0.116 by chance                                                                     | `3a_history_questions_only.txt`            |
| Overlap, without the 169 most-missed topics                           | 0.132                                          | 0.038 by chance                                                                     | `3b_without_most_missed_topics.txt`        |
| Overlap, each agent facing a different simulated patient              | 0.378                                          | 0.119 by chance                                                                     | `3c_other_patients_and_step_limits.txt`    |
| Topic types                                                           | 1,317 of 1,431 are history questions           | 78 examination findings, 9 test results, 27 not questions                           | `3d_topic_types.txt`                       |
| Second judge against the benchmark's judge                            | 87.3% agreement on 300 decisions (kappa 0.747) | 90.6% on 2,386 decisions                                                            | `4a_...`, `4b_second_judge_20_cases.txt` |
| Overlap under the second judge                                        | 0.273                                          | 0.150 by chance                                                                     | `4d_overlap_20_cases_second_judge.txt`     |
| Correct consultations missing information                             | 17.6%                                          | 44.3% with a skipped topic, same judge                                              | `4b_second_judge_20_cases.txt`             |
| Overlap of real information gaps                                      | 0.233                                          | 0.069 by chance                                                                     | `4e_overlap_20_cases_information_gaps.txt` |
| Hand check of 70 skipped topics                                       | 36 never asked, 19 partly asked                | 12 volunteered, 3 impossible to ask. Done by an AI assistant, not a clinician       | `5_hand_check_70_skipped_topics.txt`       |
| AUROC on 1,330 test consultations, skipped topics                     | 0.620 for fewest questions                     | 0.440 for low confidence                                                            | `6_review_signals_test_split.txt`          |
| AUROC on 1,330 test consultations, wrong diagnosis                    | 0.676 for low confidence                       |                                                                                     | `6_review_signals_test_split.txt`          |
| AUROC of the LLM reviewer, 216 training consultations, skipped topics | 0.608 (95% CI 0.531 to 0.680)                  | 0.583 for fewest questions; 0.564 for a checklist version                           | `7a_ai_reviewer_train_split.txt`           |
| AUROC of the LLM reviewer, wrong diagnosis                            | 0.756                                          | 0.654 for low confidence                                                            | `7a_ai_reviewer_train_split.txt`           |

The checklist version was dropped by a rule written before it was run (`7b_reviewer_selection_rule.md`).

## What this suggests for evaluation

- **Grade agents together, not only one at a time.** Whether a second model or reviewer is a real safeguard depends on whether it fails in the same places.
- **Score "asked" and "found out" separately.** The benchmark's number mixes the two.
- **Check the checklist and the judge.** Required items should be possible in the setting, and LLM judges should be checked against people.

## Limitations

- **Simulated patients.** All patients are played by an LLM, not real people.
- **Unchecked judges.** Both judges are LLMs, and neither has yet been compared with human labels.
- **Unreviewed required lists.** No clinician has reviewed the required topics for this project.
- **No measure of harm.** Skipping a question is not proof of harm.
- **One benchmark.** All results come from KlinikeBench.
- **Many comparisons.** Many numbers are reported, with no correction for multiple testing.

## Repository contents

| Path                       | Contents                                                                                                                                                      |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `results/`               | One report per finding, plus the underlying tables (`data/`) and every LLM request and answer (`llm_records/`). See [results/README.md](results/README.md) |
| `scripts/oversight/`     | The analysis code, the Gemini client, and the reviewer's prompt                                                                                               |
| `scripts/make_figure.py` | Draws the team chart from `results/2_shared_blind_spots.txt`                                                                                                |
| `figures/`               | The two charts above                                                                                                                                          |
| `data/`                  | Case metadata, and how to download the KlinikeBench records                                                                                                   |

## Re-running

These commands use the tables included here and make no LLM calls:

```
pip install -r requirements.txt
python -I scripts/oversight/analyze_omissions.py results/data/trajectory_labels.csv data/klinikebench/tasks_metadata.csv
python -I scripts/oversight/analyze_homogenization.py results/data/topic_omissions.csv --strict
python -I scripts/oversight/evaluate_review_policies.py results/data/trajectory_labels.csv --split test
python -I scripts/oversight/evaluate_review_policies.py results/data/trajectory_labels.csv --split train --monitor v1=results/data/monitor_v1_train.jsonl --monitor v2=results/data/monitor_v2_train.jsonl
python -I scripts/oversight/summarize_rejudge_all.py results/data results/data/trajectory_labels.csv
```

To rebuild the tables from the raw records, download them as described in [data/README.md](data/README.md). Then run `python -I scripts/oversight/build_dataset.py data/klinikebench results/data`. The step-limit and simulated-patient checks also need the raw records: `python -I scripts/oversight/analyze_robustness.py data/klinikebench`.

The LLM steps use `gemini-3.5-flash-lite` with seed 1234, and need an API key in `.env` (copy `.env.example`). They are `classify_topics.py`, `rejudge_sample.py`, `rejudge_all_topics.py`, `run_monitor.py` and `run_checklist_monitor.py`.

## Data and credit

The consultation records and case data come from KlinikeBench: [paper](https://arxiv.org/abs/2609.38480), [records](https://huggingface.co/datasets/anon-caa-neurips/KLINIKEBENCH-Trajectories), [cases](https://huggingface.co/datasets/anon-caa-neurips/klinikebench). They are used under CC-BY-4.0, and the tables in `results/data/` are derived from them. No real patient data is used.
