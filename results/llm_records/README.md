# Every Gemini request, as CSV files

These files hold every request sent to Gemini for the training-split analyses, and every answer it gave back, one row per request. The held-out test run of the reviewer is still in progress and is not included. They open in Excel: the files are UTF-8 with a byte-order mark, and long texts sit inside single cells with line breaks.

They are made by `scripts/oversight/export_llm_records.py`, which makes no API calls. Re-running it needs the raw KlinikeBench records (see `data/README.md`):

```
python -I scripts/oversight/export_llm_records.py data/klinikebench results/data results/llm_records
```

## Files

| File | One row per | Main columns |
| --- | --- | --- |
| `prompts.csv` | System prompt (6) | `prompt_id`, where it is defined, `fingerprint`, the full `system_prompt`, and the required `answer_format` (JSON schema) |
| `classify_topics_requests.csv` | Request (58 batches) | `request_id`, `prompt_id`, `input_text` (the 25 numbered topics sent) |
| `classify_topics_answers.csv` | Topic (1,431) | `request_id`, position in the batch, `topic`, `category`, `compound` |
| `rejudge_sample_requests.csv` | Request (300) | The consultation and `topic`, `original_judge_asked`, the full `input_text`, and the answers `answer_asked`, `answer_patient_provided`, `answer_reason`, with token counts |
| `rejudge_all_requests.csv` | Request: one consultation | The consultation, `topics_in_request`, the full `input_text`, `finish_reason`, token counts |
| `rejudge_all_answers.csv` | Topic decision | `request_id`, `topic`, the original judge's `asked` and `volunteered`, and the second judge's `answer_asked`, `answer_patient_provided`, `answer_reason` |
| `monitor_v1_requests.csv` | Request: one consultation (216) | `created_at`, `model_version`, `prompt_matches_fingerprint`, `times_sent`, the full `input_text`, the raw `output_text`, every answer field, token counts |
| `monitor_v2_requests.csv` | Request: two per consultation | `step` (1 list questions, 2 check items), the full `input_text`, `output_summary`, `finish_reason`, token counts |
| `monitor_v2_checklist_items.csv` | Checklist item | The consultation, `item`, `answer_asked`, `answer_patient_provided` |

In every file, `prompt_id` links to `prompts.csv`, and the consultation id (`request_id`, `trial_name` or `consultation`) links to `results/data/trajectory_labels.csv`.

## How exact this is

- **The inputs were not saved at run time.** The export rebuilds each `input_text` with the same code and data that sent it. No script was changed after its run (checked by file dates). For both monitors, the rebuilt system prompt matches the fingerprint stored at run time for every record.
- **Raw reply text was saved only for monitor v1** (`output_text`). For the other runs the answer was saved as its fields. The required answer format has only those fields, so nothing is lost except layout.
- **Model version and token counts were not saved for the topic classification.**
- **In monitor v1, 55 consultations were sent twice by mistake** (`times_sent` = 2). Both answers were identical, and one row is kept.
- **Both multi-day runs are complete:** `rejudge_all` has 537 consultations, and `monitor_v2` has 216 (432 requests).
