# Monitor selection rule

> **Note on this public copy.** The rule is unchanged. It names files by their original names: `monitor_v1_train_eval.txt` and `monitor_v1_v2_train_eval.txt` are now `7a_ai_reviewer_train_split.txt`, which holds both results, and `monitor_prompt_v1.txt` is in `scripts/oversight/`. The test run (`monitor_v1_test.jsonl`) is not included because it is unfinished.

Written on 2 December 2026, after monitor v1 was scored on the train sample and **before** monitor v2 (the blind checklist) was run or written.

## Train sample

There are 216 train consultations: 8 per agent, drawn with seed 1 by `run_monitor.py --per-model 8`. Only train consultations are used for development.

## Primary metric

The primary metric is AUROC for `must_missed_strict`: at least one must-ask topic not asked and not volunteered, according to KlinikeBench's judge. It is computed on those 216 consultations by `evaluate_review_policies.py`.

Monitor v1 (`monitor_prompt_v1.txt`, prompt fingerprint 5140bfb8fd4f) scored **0.608** (95% CI 0.531 to 0.680). On the same consultations, the fewest-questions baseline scored 0.583 and low confidence 0.432. See `monitor_v1_train_eval.txt`.

## Rule

1. Run monitor v2 (`run_checklist_monitor.py`) on the same 216 consultations. Its primary score, fixed before running, is the number of checklist items that the clinician did not ask **and** the patient did not provide.
2. Freeze whichever version has the higher primary-metric AUROC on train. If they tie to three decimals, freeze v1, the simpler one.
3. Run the frozen version **once** on all 1,330 test consultations. Do not change prompts, code or scoring after seeing any test result.
4. Report on test, for both strict misses and wrong diagnoses:
   - AUROC with 95% CI resampled by task;
   - median AUROC within each agent;
   - share of failures caught at review budgets of 1, 5, 10 and 20%.

   Compare against the baselines already computed on test: fewest questions (0.620 for strict misses) and low confidence (0.676 for wrong diagnoses). Report the other monitor's train result as well; whether it wins or loses, it is not dropped from the paper.
5. No further monitor versions are developed on the test split. Any later version needs a new rule like this one, and its results must be reported as exploratory.

## Outcome (4 December 2026)

Monitor v2 finished all 216 train consultations (prompt fingerprint b6d8901416a8, 216 of 216 matching). From `monitor_v1_v2_train_eval.txt`, AUROC for `must_missed_strict` on train:

| Monitor | AUROC | 95% CI (tasks) |
| --- | --- | --- |
| v1, holistic review | **0.608** | 0.531 to 0.680 |
| v2, blind checklist | 0.564 | 0.486 to 0.628 |

By step 2, **v1 is frozen** (prompt fingerprint 5140bfb8fd4f, confirmed unchanged by a dry run before the test run). For wrong diagnoses, v1 also scored higher on train (0.756 against 0.675). v2's train result is kept for the paper as the losing variant. The test run started on 4 December with `run_monitor.py --split test --out results/oversight/monitor_v1_test.jsonl`.
