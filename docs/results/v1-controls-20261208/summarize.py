"""Rebuild both v1 result tables from their recorded trials and evaluation cases."""

from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, variance

import numpy as np
from scipy.stats import t

from scripts.seed_confidence_intervals import load_final_costs, welch_interval


HERE = Path(__file__).resolve().parent
UPDATES = 750
VALIDATION = ("validation_49", "v1", "validation")
EARLY_WINDOW = ("window_35", "v1", "early_43")
GBDT = "ml_gbdt_shelf_aware"


def print_grouped_results():
    trials = load_final_costs(HERE / "grouped_trials.csv", UPDATES)
    rloo_costs = list(trials[(*VALIDATION, "rl_rloo_ppo")].values())
    print(f"RLOO-PPO {mean(rloo_costs):.1f}")
    for model, label in (("rl_ppo_gae", "PPO-GAE"), ("rl_ppo_mc", "PPO-MC")):
        ordinary = list(trials[(*VALIDATION, model)].values())
        grouped = list(trials[(*VALIDATION, f"{model}_grouped")].values())
        change = welch_interval(grouped, ordinary)
        gap = welch_interval(grouped, rloo_costs)
        print(f"| {label} | {mean(ordinary):.1f} | {mean(grouped):.1f} | "
              f"{change['diff']:+.1f} [{change['ci_low']:+.1f}, {change['ci_high']:+.1f}] | "
              f"{gap['diff']:+.1f} [{gap['ci_low']:+.1f}, {gap['ci_high']:+.1f}] |")


def read_window_cases(keys):
    cases = defaultdict(list)
    with gzip.open(HERE / "early_case_costs.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            costs = cases[row["model"], int(row["seed"])]
            case = len(costs)
            if case >= len(keys) or int(row["case"]) != case:
                raise ValueError("Unexpected case order in early_case_costs.csv.gz")
            if keys[case][:2] != [int(row["store"]), int(row["product"])]:
                raise ValueError("Cost rows and manifest list different evaluation cases")
            costs.append(float(row["cost"]))
    if any(len(costs) != len(keys) for costs in cases.values()):
        raise ValueError("Each early-window policy and seed needs a cost for every case")
    return cases


def store_cluster_interval(left, right, case_diff, stores):
    seed_interval = welch_interval(left, right)
    seed_variance = variance(left) / len(left) + variance(right) / len(right)
    unique_stores, groups = np.unique(stores, return_inverse=True)
    count = len(unique_stores)
    store_sums = np.bincount(groups, weights=case_diff - case_diff.mean())
    store_variance = count / (count - 1) * np.dot(store_sums, store_sums) / len(case_diff) ** 2
    total_variance = seed_variance + store_variance
    df = total_variance ** 2 / (
        seed_variance ** 2 / seed_interval["df"] + store_variance ** 2 / (count - 1)
    )
    half_width = t.ppf(0.975, df) * np.sqrt(total_variance)
    return seed_interval["diff"] - half_width, seed_interval["diff"] + half_width


def print_window_results():
    trials = load_final_costs(HERE / "early_trials.csv", UPDATES)
    manifest = json.loads((HERE / "eval_manifest.json").read_text(encoding="utf-8"))
    keys = manifest["eval_keys"]["inventory_replay_35.parquet:early_43"]
    stores = [key[0] for key in keys]
    cases = read_window_cases(keys)
    seed_costs = {}
    mean_cases = {}
    for model in (GBDT, "rl_rloo_ppo", "rl_grpo"):
        runs = trials[(*EARLY_WINDOW, model)]
        seed_costs[model] = list(runs.values())
        vectors = np.array([cases[model, seed] for seed in runs])
        if not np.allclose(vectors.mean(axis=1), seed_costs[model], rtol=0, atol=5e-5):
            raise ValueError("Early-window case costs do not reproduce the per-seed trial means")
        mean_cases[model] = vectors.mean(axis=0)
    reference = seed_costs[GBDT]
    print(f"GBDT Shelf-Aware {mean(reference):.1f}")
    for model, label in (("rl_rloo_ppo", "RLOO-PPO"), ("rl_grpo", "GRPO")):
        costs = seed_costs[model]
        interval = store_cluster_interval(costs, reference, mean_cases[model] - mean_cases[GBDT], stores)
        print(f"| {label} | {mean(costs):.1f} | {mean(costs) - mean(reference):+.1f} | "
              f"[{interval[0]:+.1f}, {interval[1]:+.1f}] |")


if __name__ == "__main__":
    print_grouped_results()
    print()
    print_window_results()
