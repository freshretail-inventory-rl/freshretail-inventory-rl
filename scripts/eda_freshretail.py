"""FreshRetailNet-50K simulator-design EDA script.

Measures exact empirical statistics needed to finalize the inventory RL simulator:
1. Schema, date coverage, and train/eval continuity.
2. Consecutive non-stockout window lengths (for Mode B vs Mode C decision).
3. Per-series sale_amount distribution, granularity, zero ratio, and max/mean ratio (for Action space).
4. Stockout flag noise & hourly stockout profile.
5. Exogenous feature correlations / lift on non-stockout rows (for Observation space).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "freshretailnet-50k" / "data"


def max_consecutive_true(mask_2d: np.ndarray) -> np.ndarray:
    """Compute max consecutive True run length along axis=1 for a 2D bool array (N, T)."""
    n, t = mask_2d.shape
    max_run = np.zeros(n, dtype=np.int32)
    cur_run = np.zeros(n, dtype=np.int32)
    for col in range(t):
        v = mask_2d[:, col]
        cur_run = np.where(v, cur_run + 1, 0)
        max_run = np.maximum(max_run, cur_run)
    return max_run


def main() -> None:
    cols_scalar = [
        "city_id",
        "store_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "product_id",
        "dt",
        "sale_amount",
        "stock_hour6_22_cnt",
        "discount",
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ]

    print("=" * 72)
    print("1. BASIC STRUCTURE & TRAIN/EVAL CONTINUITY")
    print("=" * 72)
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols_scalar)
    ev = pd.read_parquet(DATA_DIR / "eval.parquet", columns=cols_scalar)

    for name, df in [("train", train), ("eval", ev)]:
        n_series = df.groupby(["store_id", "product_id"]).ngroups
        print(
            f"[{name}] rows={len(df):,}, series={n_series:,}, "
            f"stores={df['store_id'].nunique()}, products={df['product_id'].nunique()}, "
            f"cities={df['city_id'].nunique()}, dt={df['dt'].min()} ~ {df['dt'].max()} "
            f"({df['dt'].nunique()} days)"
        )

    # Check if train + eval have identical (store_id, product_id) keys and 97 continuous days
    train_keys = set(zip(train["store_id"], train["product_id"]))
    eval_keys = set(zip(ev["store_id"], ev["product_id"]))
    print(f"Key overlap: train==eval? {train_keys == eval_keys} (common={len(train_keys & eval_keys):,})")

    # Sort train by (store_id, product_id, dt) and reshape into (50000, 90)
    train_sorted = train.sort_values(["store_id", "product_id", "dt"], kind="mergesort")
    counts = train_sorted.groupby(["store_id", "product_id"]).size()
    print(f"Train days per series: min={counts.min()}, max={counts.max()}, all_90={(counts == 90).all()}")

    n_series = len(counts)
    t_train = int(counts.iloc[0])
    sales_mat = train_sorted["sale_amount"].to_numpy(dtype=np.float64).reshape(n_series, t_train)
    so_cnt_mat = train_sorted["stock_hour6_22_cnt"].to_numpy(dtype=np.int32).reshape(n_series, t_train)

    print("\n" + "=" * 72)
    print("2. CONSECUTIVE NON-STOCKOUT WINDOWS (TRAIN 90 DAYS, 50,000 SERIES)")
    print("=" * 72)
    for label, mask in [
        ("Strict (stock_hour6_22_cnt == 0)", so_cnt_mat == 0),
        ("Relaxed (stock_hour6_22_cnt <= 2)", so_cnt_mat <= 2),
    ]:
        runs = max_consecutive_true(mask)
        print(f"\n[{label}]")
        print(
            f"  max_run quantiles: P10={np.percentile(runs, 10):.0f}, P25={np.percentile(runs, 25):.0f}, "
            f"P50={np.percentile(runs, 50):.0f}, P75={np.percentile(runs, 75):.0f}, P90={np.percentile(runs, 90):.0f}"
        )
        for w in [7, 14, 21, 28, 45, 60, 90]:
            cnt = int((runs >= w).sum())
            print(f"  >= {w:2d} consecutive days: {cnt:6,d} / {n_series:,} ({cnt / n_series * 100:5.2f}%)")

    # Series-level overall stockout day ratio
    so_day_ratio = (so_cnt_mat > 0).mean(axis=1)
    print(
        f"\nPer-series stockout-day ratio (stock_hour6_22_cnt > 0): "
        f"mean={so_day_ratio.mean():.3f}, P10={np.percentile(so_day_ratio, 10):.3f}, "
        f"P25={np.percentile(so_day_ratio, 25):.3f}, P50={np.percentile(so_day_ratio, 50):.3f}, "
        f"P75={np.percentile(so_day_ratio, 75):.3f}, P90={np.percentile(so_day_ratio, 90):.3f}"
    )

    print("\n" + "=" * 72)
    print("3. SALE_AMOUNT DISTRIBUTION & ACTION SPACE SIZING")
    print("=" * 72)
    flat_sales = sales_mat.ravel()
    q_pts = [0, 5, 10, 25, 50, 75, 90, 95, 99, 100]
    q_vals = np.percentile(flat_sales, q_pts)
    print("Row-level sale_amount quantiles:")
    print("  " + ", ".join(f"P{p}={v:.3f}" for p, v in zip(q_pts, q_vals)))
    print(f"  Zero sale_amount rows: {(flat_sales == 0).mean() * 100:.2f}%")
    print(f"  Negative sale_amount rows: {(flat_sales < 0).sum()}")

    # Check numeric granularity (fractional parts)
    sample_vals = flat_sales[:200_000]
    for mult in [1, 10, 100, 1000]:
        frac_int = np.isclose(sample_vals * mult, np.round(sample_vals * mult), atol=1e-6).mean()
        print(f"  Multiple of {1/mult:.3f}: {frac_int * 100:.2f}%")

    # Per-series statistics (mean, std, CV, max/mean, zero ratio)
    s_mean = sales_mat.mean(axis=1)
    s_std = sales_mat.std(axis=1)
    s_max = sales_mat.max(axis=1)
    s_zero = (sales_mat == 0).mean(axis=1)
    valid = s_mean > 1e-9
    s_cv = s_std[valid] / s_mean[valid]
    s_max_ratio = s_max[valid] / s_mean[valid]

    print("\nPer-series statistics (across 50,000 series):")
    for name, arr in [
        ("series mean", s_mean),
        ("series std", s_std),
        ("series CV (std/mean)", s_cv),
        ("series max/mean", s_max_ratio),
        ("series zero-day ratio", s_zero),
    ]:
        print(
            f"  {name:22s}: P10={np.percentile(arr, 10):.3f}, P25={np.percentile(arr, 25):.3f}, "
            f"P50={np.percentile(arr, 50):.3f}, P75={np.percentile(arr, 75):.3f}, "
            f"P90={np.percentile(arr, 90):.3f}, P95={np.percentile(arr, 95):.3f}"
        )

    # Also check non-stockout-only daily sale / series_mean ratio (to design demand_multiple levels)
    no_so = so_cnt_mat == 0
    s_mean_noso = np.where(no_so.sum(axis=1) > 0, (sales_mat * no_so).sum(axis=1) / np.maximum(no_so.sum(axis=1), 1), 0.0)
    # Ratio of daily sale to series non-stockout mean
    mask_pos = no_so & (s_mean_noso[:, None] > 1e-6)
    rel_demand = (sales_mat / np.maximum(s_mean_noso[:, None], 1e-6))[mask_pos]
    print("\nDaily demand / series-mean ratio (on non-stockout days):")
    print(
        "  "
        + ", ".join(
            f"P{p}={np.percentile(rel_demand, p):.2f}x"
            for p in [10, 25, 50, 75, 90, 95, 99]
        )
    )

    print("\n" + "=" * 72)
    print("4. STOCKOUT FLAG NOISE & HOURLY STOCKOUT PROFILE")
    print("=" * 72)
    full_day_6_22 = so_cnt_mat == 16
    print(f"stock_hour6_22_cnt == 16 rows: {full_day_6_22.sum():,} ({full_day_6_22.mean() * 100:.2f}%)")
    print(
        f"  among them, sale_amount > 0: {(sales_mat[full_day_6_22] > 0).mean() * 100:.2f}% "
        f"(mean sale={sales_mat[full_day_6_22].mean():.3f})"
    )
    print(
        f"sale_amount == 0 & stock_hour6_22_cnt == 0 (true zero demand): "
        f"{((sales_mat == 0) & (so_cnt_mat == 0)).mean() * 100:.2f}%"
    )
    print(
        f"sale_amount == 0 & stock_hour6_22_cnt > 0 (potentially censored zero): "
        f"{((sales_mat == 0) & (so_cnt_mat > 0)).mean() * 100:.2f}%"
    )

    # Sample hourly stockout profile on 200,000 rows for speed
    hrs = pd.read_parquet(DATA_DIR / "train.parquet", columns=["hours_stock_status", "sale_amount"])
    sample_idx = np.linspace(0, len(hrs) - 1, 200_000, dtype=int)
    hrs_sample = hrs.iloc[sample_idx]
    h_mat = np.vstack(hrs_sample["hours_stock_status"].to_numpy())
    h_prob = h_mat.mean(axis=0)
    all_24 = h_mat.sum(axis=1) == 24
    print(
        f"24h stockout (sampled 200k): {all_24.mean() * 100:.2f}%, "
        f"among them sale_amount > 0: {(hrs_sample['sale_amount'].to_numpy()[all_24] > 0).mean() * 100:.2f}%"
    )
    print("Hourly stockout rate (00h..23h):")
    print("  00-05h:", " ".join(f"{h:02d}:{h_prob[h]*100:4.1f}%" for h in range(0, 6)))
    print("  06-11h:", " ".join(f"{h:02d}:{h_prob[h]*100:4.1f}%" for h in range(6, 12)))
    print("  12-17h:", " ".join(f"{h:02d}:{h_prob[h]*100:4.1f}%" for h in range(12, 18)))
    print("  18-23h:", " ".join(f"{h:02d}:{h_prob[h]*100:4.1f}%" for h in range(18, 24)))

    print("\n" + "=" * 72)
    print("5. EXOGENOUS FEATURE SIGNAL ON NON-STOCKOUT ROWS (FOR OBSERVATION SPACE)")
    print("=" * 72)
    ns = train[train["stock_hour6_22_cnt"] == 0].copy()
    ns["dow"] = pd.to_datetime(ns["dt"]).dt.dayofweek
    ns["is_discounted"] = (ns["discount"] < 0.999).astype(int)

    # Compute relative sale (sale / series mean) so cross-SKU scale doesn't confound correlations
    series_avg = ns.groupby(["store_id", "product_id"])["sale_amount"].transform("mean")
    ns["rel_sale"] = np.where(series_avg > 1e-6, ns["sale_amount"] / series_avg, np.nan)

    print(f"Non-stockout rows analyzed: {len(ns):,} ({len(ns)/len(train)*100:.1f}% of train)")
    for col in ["holiday_flag", "activity_flag", "is_discounted"]:
        g = ns.groupby(col)["rel_sale"].agg(["count", "mean"])
        m0 = g.loc[0, "mean"] if 0 in g.index else np.nan
        m1 = g.loc[1, "mean"] if 1 in g.index else np.nan
        lift = (m1 / m0 - 1.0) * 100 if m0 and not np.isnan(m0) else np.nan
        print(f"  {col:15s}: 0 -> {m0:.3f}x, 1 -> {m1:.3f}x (lift = {lift:+.1f}%)")

    dow_means = ns.groupby("dow")["rel_sale"].mean()
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print("  Day-of-week rel_sale:", " ".join(f"{dow_names[d]}={dow_means[d]:.3f}x" for d in range(7)))

    print("  Pearson corr with rel_sale (within-SKU normalized):")
    for col in ["discount", "activity_flag", "holiday_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]:
        c = ns[col].corr(ns["rel_sale"])
        print(f"    {col:16s}: r = {c:+.4f}")

    # Missing values check
    nulls = train.isna().sum()
    nulls = nulls[nulls > 0]
    print(f"\nMissing values in train scalar cols: {dict(nulls) if len(nulls) else 'None'}")


if __name__ == "__main__":
    main()
