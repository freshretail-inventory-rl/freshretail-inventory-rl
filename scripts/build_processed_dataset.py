"""Build preprocessed FreshRetailNet-50K dataset with x10 quantity scaling,
Stratified Unseen Store split (70/15/15), and leak-free empirical-Bayes intraday demand recovery.

Demand recovery (rows with at least one stockout hour in the 24h status array):

    D_hat = Y_in + (1 - W) * lam,   lam = (b * mu + Y_in) / (b + W)

  Y_in : sales in hours with in-stock credit (status == 0, plus stockout-flagged hours that still
         recorded sales when SALES_HOUR_CREDIT_ALPHA > 0 — that is the hour in which the shelf emptied)
  W    : credited share of the day's demand profile (flagged-with-sales hours count with weight alpha)
         (profile = first_category_id x is_weekend, estimated on TRAIN-store non-stockout days only)
  mu   : the series' mean sales on non-stockout days within the dataset's train period (d0-89);
         stockout days never enter mu, so the day being recovered is never part of its own prior
  b    : prior strength in "days" (PRIOR_STRENGTH_B), chosen on TRAIN stores by
         scripts/eval_demand_recovery.py

W = 1 gives D_hat = Y_in (observed); W -> 0 gives D_hat -> mu. No threshold, no cap, no fallback branch.

Outputs saved to `data/processed/`:
  - freshretail_processed.parquet : full 97-day panel with scaled & recovered demand columns
  - store_splits.parquet          : deterministic city-stratified store_id -> split mapping
  - intraday_profiles.parquet     : 24-hour demand profiles estimated ONLY from train non-stockout days
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "freshretailnet-50k" / "data"
OUT_DIR = ROOT / "data" / "processed"

SCALE_FACTOR = 10.0
MIN_SERIES_MEAN_RAW = 0.05  # excludes 16 dead series out of 50,000
N_SERIES_RAW = 50_000
T_TOTAL = 97
TRAIN_PERIOD_DAYS = 90      # dataset train.parquet covers d0-89; d90-96 (eval.parquet) never feeds mu
PRIOR_STRENGTH_B = 1.0          # selected on TRAIN stores by scripts/eval_demand_recovery.py (see its log)
SALES_HOUR_CREDIT_ALPHA = 0.5   # in-stock credit for stockout-flagged hours with sales; selected the same way
SEED = 42
CHUNK_ROWS = 250_000

RAW_COLS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dt",
    "sale_amount",
    "hours_sale",
    "stock_hour6_22_cnt",
    "hours_stock_status",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
]


def assign_stratified_store_splits(meta_stores: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """City-stratified 70 / 15 / 15 Unseen Store split."""
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    for city_id, grp in meta_stores.groupby("city_id", sort=True):
        store_ids = rng.permutation(grp["store_id"].to_numpy())
        n = len(store_ids)
        n_tr = max(1, int(round(0.70 * n)))
        n_va = max(1, int(round(0.15 * n))) if n >= 3 else 0
        if n_tr + n_va >= n and n >= 3:
            n_tr = n - 2
            n_va = 1
        for i, sid in enumerate(store_ids):
            if i < n_tr:
                sp = "train"
            elif i < n_tr + n_va:
                sp = "val"
            else:
                sp = "eval"
            records.append({"city_id": int(city_id), "store_id": int(sid), "split": sp})
    return pd.DataFrame(records).sort_values("store_id").reset_index(drop=True)


def load_panel(cols: list[str] = RAW_COLS) -> pd.DataFrame:
    """Load train + eval parquet as one (series x 97 days) panel sorted by (store, product, day)."""
    tr = pd.read_parquet(RAW_DIR / "train.parquet", columns=cols)
    ev = pd.read_parquet(RAW_DIR / "eval.parquet", columns=cols)
    df = pd.concat([tr, ev], ignore_index=True)
    del tr, ev
    dt_ts = pd.to_datetime(df["dt"])
    df["day_idx"] = (dt_ts - dt_ts.min()).dt.days.astype(np.int16)
    df["dow"] = dt_ts.dt.day_of_week.astype(np.int8)
    df["is_weekend"] = (df["dow"] >= 5).astype(np.int8)
    df = df.sort_values(["store_id", "product_id", "day_idx"], kind="mergesort").reset_index(drop=True)
    assert len(df) == N_SERIES_RAW * T_TOTAL
    return df


def filter_dead_series(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop series whose non-stockout mean (raw units, all 97 days) is below MIN_SERIES_MEAN_RAW."""
    sales_raw = df["sale_amount"].to_numpy(dtype=np.float32).reshape(N_SERIES_RAW, T_TOTAL)
    no_so_raw = df["stock_hour6_22_cnt"].to_numpy(dtype=np.int16).reshape(N_SERIES_RAW, T_TOTAL) == 0
    ns_mean_raw = (sales_raw * no_so_raw).sum(axis=1) / np.maximum(no_so_raw.sum(axis=1), 1)
    keep_series = ns_mean_raw >= MIN_SERIES_MEAN_RAW
    df = df.loc[np.repeat(keep_series, T_TOTAL)].reset_index(drop=True)
    return df, int(keep_series.sum())


def attach_store_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Assign the canonical split; returns the store_id -> split table (also written to disk by main)."""
    store_meta = df[["store_id", "city_id"]].drop_duplicates().sort_values("store_id")
    store_splits = assign_stratified_store_splits(store_meta, seed=SEED)
    split_map = dict(zip(store_splits["store_id"], store_splits["split"]))
    df["split"] = df["store_id"].map(split_map).astype("category")
    return store_splits


def estimate_intraday_profiles(df: pd.DataFrame) -> tuple[np.ndarray, dict, np.ndarray, pd.DataFrame]:
    """24h demand-share profiles per (first_category_id, is_weekend) from TRAIN-store non-stockout days only.

    Returns (profiles[n_keys, 24], key_to_idx, global_profile[24], profile_table).
    """
    train_ns = df.loc[(df["split"] == "train") & (df["stock_hour6_22_cnt"] == 0), ["first_category_id", "is_weekend", "hours_sale"]]
    hours_sale_tr = np.vstack(train_ns["hours_sale"].to_numpy()).astype(np.float64)
    grp_keys = list(zip(train_ns["first_category_id"].to_numpy(), train_ns["is_weekend"].to_numpy()))
    unique_keys = sorted(set(grp_keys))
    key_to_idx = {k: i for i, k in enumerate(unique_keys)}
    grp_idx = np.fromiter((key_to_idx[k] for k in grp_keys), dtype=np.int32, count=len(grp_keys))

    profile_sums = np.zeros((len(unique_keys), 24), dtype=np.float64)
    np.add.at(profile_sums, grp_idx, hours_sale_tr)
    global_profile = hours_sale_tr.sum(axis=0)
    global_profile /= max(global_profile.sum(), 1e-9)

    profiles = np.zeros_like(profile_sums)
    rows = []
    for i, (cat_id, wknd) in enumerate(unique_keys):
        tot = profile_sums[i].sum()
        profiles[i] = profile_sums[i] / tot if tot > 1e-6 else global_profile
        rows.append({"first_category_id": int(cat_id), "is_weekend": int(wknd), **{f"w_{h:02d}": float(profiles[i, h]) for h in range(24)}})
    return profiles, key_to_idx, global_profile, pd.DataFrame(rows)


def row_profiles(cat: np.ndarray, wknd: np.ndarray, profiles: np.ndarray, key_to_idx: dict, global_profile: np.ndarray) -> np.ndarray:
    """(n, 24) profile for each row; unseen (category, weekend) keys get the global profile."""
    p_idx = np.array([key_to_idx.get((int(c), int(w)), -1) for c, w in zip(cat, wknd)], dtype=np.int32)
    return np.where(p_idx[:, None] >= 0, profiles[np.maximum(p_idx, 0)], global_profile[None, :])


def train_period_prior_mean(sale_qty: np.ndarray, stock_cnt: np.ndarray, n_series: int) -> tuple[np.ndarray, int]:
    """Per-series prior mean mu (x10 units) from non-stockout days in d0-89 only.

    Series with no non-stockout day in that window fall back to their mean observed sales in d0-89
    (a censored, i.e. conservative, estimate). Returns (mu[n_series], n_fallback).
    """
    sales = sale_qty.reshape(n_series, T_TOTAL)[:, :TRAIN_PERIOD_DAYS]
    ns = (stock_cnt.reshape(n_series, T_TOTAL) == 0)[:, :TRAIN_PERIOD_DAYS]
    ns_cnt = ns.sum(axis=1)
    mu = np.where(ns_cnt > 0, (sales * ns).sum(axis=1) / np.maximum(ns_cnt, 1), sales.mean(axis=1))
    return mu, int((ns_cnt == 0).sum())


def in_stock_weights(status: np.ndarray, hourly_sales: np.ndarray, alpha: float) -> np.ndarray:
    """Per-hour in-stock credit in [0, 1].

    status == 0 -> 1.0. A stockout-flagged hour that still recorded sales is the hour in which the
    shelf emptied (it was partly in stock); it gets credit `alpha`. Flagged hours with no sales -> 0.
    """
    return np.where(status == 0, 1.0, np.where(hourly_sales > 0, alpha, 0.0))


def observed_inputs(status: np.ndarray, hourly_sales: np.ndarray, profile: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """(Y, W) for eb_recover: Y = sales in hours with any in-stock credit, W = credited profile share."""
    credit = in_stock_weights(status, hourly_sales, alpha)
    y = (hourly_sales * (credit > 0)).sum(axis=1)
    w = (credit * profile).sum(axis=1)
    return y, w


def eb_recover(y_in: np.ndarray, w_in: np.ndarray, mu: np.ndarray, b: float) -> np.ndarray:
    """Empirical-Bayes (Gamma-Poisson) recovered daily demand: Y_in + (1 - W) * (b*mu + Y_in) / (b + W)."""
    if b <= 0:
        raise ValueError(f"prior strength b must be > 0 (got {b}); b = 0 divides by zero when W = 0")
    lam = (b * mu + y_in) / (b + w_in)
    return y_in + (1.0 - w_in) * lam


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw train + eval parquet...")
    df = load_panel()

    df, n_series = filter_dead_series(df)
    print(f"2. Filtering dead series (< {MIN_SERIES_MEAN_RAW}): kept {n_series:,} / {N_SERIES_RAW:,}")

    store_splits = attach_store_splits(df)
    store_splits.to_parquet(OUT_DIR / "store_splits.parquet", index=False)

    # Apply x10 scaling to observed sales
    df["sale_qty"] = (df["sale_amount"].to_numpy(dtype=np.float64) * SCALE_FACTOR).astype(np.float32)
    df["is_non_stockout"] = (df["stock_hour6_22_cnt"] == 0).astype(np.int8)

    print("3. Estimating 24-hour intraday profiles on TRAIN non-stockout rows only...")
    profiles, key_to_idx, global_profile, profile_table = estimate_intraday_profiles(df)
    profile_table.to_parquet(OUT_DIR / "intraday_profiles.parquet", index=False)

    print(f"4. Computing empirical-Bayes recovered demand (b = {PRIOR_STRENGTH_B}, prior from d0-{TRAIN_PERIOD_DAYS - 1})...")
    n_rows = len(df)
    sale_qty_arr = df["sale_qty"].to_numpy(dtype=np.float64)
    mu_series, n_mu_fb = train_period_prior_mean(sale_qty_arr, df["stock_hour6_22_cnt"].to_numpy(), n_series)
    mu_row = np.repeat(mu_series, T_TOTAL)
    print(f"   prior mean fallback (no non-stockout day in d0-{TRAIN_PERIOD_DAYS - 1}): {n_mu_fb} series")

    cat_arr = df["first_category_id"].to_numpy()
    wknd_arr = df["is_weekend"].to_numpy()
    status_col = df["hours_stock_status"]
    hours_col = df["hours_sale"]

    in_stock_weight = np.ones(n_rows, dtype=np.float32)
    demand = sale_qty_arr.copy()
    recovery_flag = np.zeros(n_rows, dtype=np.int8)  # 0 = no stockout hour in 24h (observed), 1 = recovered

    for start in range(0, n_rows, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, n_rows)
        status = np.vstack(status_col.iloc[start:end].to_numpy())  # 1 = stockout, 0 = in-stock
        local = np.flatnonzero(status.sum(axis=1) > 0)
        if len(local) == 0:
            continue
        pos = start + local
        hours = np.vstack(hours_col.iloc[pos].to_numpy()) * SCALE_FACTOR
        prof = row_profiles(cat_arr[pos], wknd_arr[pos], profiles, key_to_idx, global_profile)
        y_in, w_in = observed_inputs(status[local], hours, prof, SALES_HOUR_CREDIT_ALPHA)
        demand[pos] = eb_recover(y_in, w_in, mu_row[pos], PRIOR_STRENGTH_B)
        in_stock_weight[pos] = w_in.astype(np.float32)
        recovery_flag[pos] = 1

    df["in_stock_weight"] = in_stock_weight
    df["demand_intraday"] = demand.astype(np.float32)
    df["demand_intraday_int"] = np.floor(demand + 0.5).astype(np.int32)  # half-up rounding
    df["recovery_flag"] = recovery_flag
    df["series_obs_mean"] = mu_row.astype(np.float32)  # pre-recovery statistic for scenario filtering

    keep_cols = [
        "split",
        "city_id",
        "store_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "product_id",
        "dt",
        "day_idx",
        "dow",
        "is_weekend",
        "sale_qty",
        "demand_intraday",
        "demand_intraday_int",
        "series_obs_mean",
        "is_non_stockout",
        "stock_hour6_22_cnt",
        "in_stock_weight",
        "recovery_flag",
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ]
    out_path = OUT_DIR / "freshretail_processed.parquet"
    df[keep_cols].to_parquet(out_path, index=False)
    print(f"5. Saved processed dataset to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    print("\n" + "=" * 76)
    print("PROCESSED DATASET SUMMARY (x10 SCALED QUANTITY UNITS)")
    print("=" * 76)
    for sp in ["train", "val", "eval"]:
        sub = df[df["split"] == sp]
        print(
            f"  [{sp:5s}] stores={sub['store_id'].nunique():3d}, "
            f"series={sub.groupby(['store_id', 'product_id']).ngroups:5,d}, "
            f"rows={len(sub):9,d}, "
            f"mean_obs={sub['sale_qty'].mean():.2f}, mean_rec={sub['demand_intraday'].mean():.2f}"
        )

    print("\nRecovery flag breakdown (all rows):")
    for flag, label in [(0, "Observed (no stockout hour)"), (1, "EB recovered (>=1 stockout hour)")]:
        cnt = int((df["recovery_flag"] == flag).sum())
        print(f"  {flag} ({label:33s}): {cnt:9,d} ({cnt / n_rows * 100:5.2f}%)")
    print(f"  demand below observed sale_qty (flag-noise sales in stockout hours): {(demand < sale_qty_arr - 1e-6).mean() * 100:.2f}% of rows")

    q_pts = [0, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    for col in ["sale_qty", "demand_intraday", "demand_intraday_int"]:
        qv = np.percentile(df[col].to_numpy(), q_pts)
        print(f"\nRow quantiles [{col}]:")
        print("  " + ", ".join(f"P{p}={v:.2f}" for p, v in zip(q_pts, qv)))
        print(f"  Zero ratio: {(df[col] == 0).mean() * 100:.2f}%, Mean: {df[col].mean():.2f}, Std: {df[col].std():.2f}")

    rec_mat = df["demand_intraday"].to_numpy(dtype=np.float64).reshape(n_series, T_TOTAL)
    s_mean = rec_mat.mean(axis=1)
    s_std = rec_mat.std(axis=1)
    s_max = rec_mat.max(axis=1)
    rel_rec = (rec_mat / np.maximum(s_mean[:, None], 1e-6)).ravel()

    print("\nPer-series statistics [demand_intraday, x10 units]:")
    for lbl, arr in [
        ("series mean (units/day)", s_mean),
        ("series std  (units/day)", s_std),
        ("series max  (units/day)", s_max),
        ("series CV (std/mean)", s_std / np.maximum(s_mean, 1e-6)),
        ("series max / mean", s_max / np.maximum(s_mean, 1e-6)),
        ("series_obs_mean (prior)", mu_series),
    ]:
        print(
            f"  {lbl:25s}: P10={np.percentile(arr, 10):6.2f}, P25={np.percentile(arr, 25):6.2f}, "
            f"P50={np.percentile(arr, 50):6.2f}, P75={np.percentile(arr, 75):6.2f}, "
            f"P90={np.percentile(arr, 90):6.2f}, P95={np.percentile(arr, 95):6.2f}"
        )

    print("\nDaily demand_intraday / series_mean ratio:")
    print("  " + ", ".join(f"P{p}={np.percentile(rel_rec, p):.2f}x" for p in [10, 25, 50, 75, 90, 95, 99]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the FreshRetailNet-50K panel, store splits, and intraday profiles in data/processed/."
    )
    parser.parse_args()
    main()
