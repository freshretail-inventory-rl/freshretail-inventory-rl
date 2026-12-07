# Campaign result archive (2026-12-04)

`campaign_results_20261204.zip` holds the raw outputs of the two campaigns compared in `docs/experiments.md` §2-2
(`.job_cache` excluded). No trained model weights are included; the scripts do not save them.

| Folder | Role | Command (key arguments) |
|---|---|---|
| `regression_campaign_20261204` | "before" (`factored_mlp`) | `--arch factored_mlp --updates 1000 --episodes-per-update 32 --group-size 4 --hidden-size 128 --learning-rate 1e-3 --seeds 42 43 44 45 46 --checkpoints 50 100 200 350 500 750 1000 --eval-cases 512 --eval-seed 43 --include-ablation` |
| `optimized_rl_campaign_20261204` | "after" (`hurdle_mlp`) | `--arch hurdle_mlp --updates 750 --episodes-per-update 64 --group-size 8 --hidden-size 128 --learning-rate 1.5e-3 --minibatch-size 256 --seeds 42 43 44 45 46 --checkpoints 50 150 300 500 750 --eval-cases 512 --eval-seed 43 --include-ablation` |

Shared arguments: `scripts/run_local_campaign.py --replay-49 data/processed/inventory_replay_49.parquet --replay-70 data/processed/inventory_replay_70.parquet --presets v0 v1 v2 --algos grpo rloo_ppo ppo_gae ppo_mc dqn a2c --telemetry-stride 10 --ml-max-samples 15000 --ml-tune-cases 48 --workers 8`.

`seed_ci_vs_gbdt_sa_20261204.json` holds the training-seed Welch 95% intervals of RL − GBDT Shelf-Aware for
`optimized_rl_campaign_20261204` (the interval the README key conclusion quotes):
`python scripts/seed_confidence_intervals.py <unzipped>/optimized_rl_campaign_20261204 --models rl_rloo_ppo rl_grpo rl_ppo_gae rl_ppo_mc --output seed_ci_vs_gbdt_sa_20261204.json`.

Notes
- The regression JSON metadata does not record `learning_rate` / `group_size`; the values above come from the command line used.
- Current code (shared encoder and cosine schedule) does not reproduce the "before" numbers with `--arch factored_mlp`.
- Test-period numbers (`final`, `unseen`) come from the `refit_70` phase (trained on days 0-69).
