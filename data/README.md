# Data

Only `klinikebench/tasks_metadata.csv` is stored here. It was made by `scripts/oversight/fetch_task_metadata.py` from the [KlinikeBench tasks](https://huggingface.co/datasets/anon-caa-neurips/klinikebench) (CC-BY-4.0). No real patient data is used.

The raw consultation records are not stored, because of their size. To download them, save each file below to `data/klinikebench/`:

`https://huggingface.co/datasets/anon-caa-neurips/KLINIKEBENCH-Trajectories/resolve/main/data/<name>.parquet`

- `leaderboard-00000-of-00004` to `leaderboard-00003-of-00004`
- `patient_simulator_grid-00000-of-00002` and `patient_simulator_grid-00001-of-00002`
- `step_cap_ablation-00000-of-00001`

Do not send real patient records to a free LLM tier. Free tiers may use prompts to improve the provider's products.
