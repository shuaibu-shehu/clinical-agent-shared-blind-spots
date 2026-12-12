# Results

The numbered files are plain-text reports, one per finding in the [main README](../README.md). The numbers match the README's sections. `data/` holds the tables the reports are computed from, and `llm_records/` holds every request sent to the LLM and its answer.

## Reports

| File | What it shows | Where to look |
| --- | --- | --- |
| `1_skipped_questions.txt` | How often agents get the diagnosis right but skip a required question, by severity, developer, agent and stated confidence | The first lines, and the table "by model" |
| `2_shared_blind_spots.txt` | Whether agents from different developers skip the same topics | "shuffle test" (observed overlap against chance) and "ensemble coverage" (teams of agents) |
| `3a_history_questions_only.txt` | The same, keeping only ordinary history questions | "shuffle test" |
| `3b_without_most_missed_topics.txt` | The same, without the topics that at least half of the agents missed | "shuffle test" |
| `3c_other_patients_and_step_limits.txt` | The same agents facing 11 different simulated patients, and with higher step limits | Parts A and B |
| `3d_topic_types.txt` | Required topics sorted by an LLM into history questions, examination findings, test results and non-questions | The first lines |
| `4a_second_judge_300_decisions.txt` | A second LLM judge re-checks 300 of the benchmark judge's decisions | "agreement" and the examples |
| `4b_second_judge_20_cases.txt` | Every decision for all 27 agents on 20 cases, under four definitions of "missed" | The table at the top |
| `4c`, `4d`, `4e` `_overlap_20_cases_*.txt` | Overlap between developers on those 20 cases: original judge, second judge, and real information gaps only | "shuffle test" |
| `5_hand_check_70_skipped_topics.txt` and `_labels.csv` | 70 skipped topics read one by one, with a label for each. Done by an AI assistant, not a clinician | The `.csv` gives the label for each numbered case in the `.txt` |
| `6_review_signals_test_split.txt` | How well simple signals, such as fewest questions asked or low confidence, rank the consultations a human should check | AUROC column: 0.5 is chance, 1 is perfect |
| `7a_ai_reviewer_train_split.txt` | Two versions of an LLM reviewer against the same simple signals, on 216 training consultations | Rows `v1_*` and `v2_*` |
| `7b_reviewer_selection_rule.md` | The rule for choosing between the two reviewers, written before the second one ran, and its outcome | "Rule" and "Outcome" |

**Terms used in the reports.**

- **Strict rule:** a topic counts as missed only if the agent did not ask it and the patient did not volunteer it.
- **phi:** a correlation between two agents' misses. 0 means unrelated and 1 means identical.
- **Within-task shuffle:** the overlap expected by chance, keeping each case's difficulty.
- **Rescue:** when one agent misses a topic, the chance that another agent asks it.
- **AUROC:** how well a score ranks failures above non-failures. 0.5 is chance.
- **R@k%:** the share of failures caught when a human reviews the top k% of consultations.

## Tables in `data/`

| File | One row per |
| --- | --- |
| `trajectory_labels.csv` | Consultation (8,897): agent, developer, case, split, whether the diagnosis was correct, topics missed, confidence, and counts such as questions asked |
| `topic_omissions.csv` | Consultation and required topic (39,694): whether the agent asked it, and whether the patient volunteered it |
| `topic_classes.csv` | Topic text (1,431): its type, given by the LLM |
| `rejudge_all_topics_*.csv` | Consultation and topic on the 20 re-judged cases, in the same format as `topic_omissions.csv`, for each definition |
| `rejudge_sample.jsonl`, `rejudge_all.jsonl` | The second judge's raw answers |
| `monitor_v1_train.jsonl`, `monitor_v2_train.jsonl` | The two reviewers' answers on the 216 training consultations |
| `monitor_v1_train_with_duplicates.jsonl` | The first reviewer's raw log, in which 55 consultations were sent twice by mistake. The answers were identical, and the main file keeps one |
