"""Synthetic-censoring (MNAR) backtest for the demand recovery used in build_processed_dataset.py.

Ground truth: days whose 24h status is fully in-stock, so the hourly sales ARE the demand.
Censoring:   give each target day a synthetic opening stock S = the u-quantile (u ~ U(0.2, 1.0)) of its
             series' non-stockout daily sales. Hours after cumulative demand exceeds S are stocked out;
             the crossing hour sells the remainder and is FLAGGED stockout (as the real flag does).
             Demand-dependent censoring = MNAR, like real stockouts.
Protocol:    prior strength b is chosen on TRAIN-store targets only; the comparison table is reported
             on VAL + EVAL-store targets. Priors are leave-one-out so a target never informs its own mu,
             mirroring production where the recovered (stockout) day never enters mu.

Run:  .venv/bin/python scripts/eval_demand_recovery.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from build_processed_dataset import (
    SCALE_FACTOR,
    SEED,
    T_TOTAL,
    TRAIN_PERIOD_DAYS,
    attach_store_splits,
    eb_recover,
    estimate_intraday_profiles,
    filter_dead_series,
    load_panel,
    observed_inputs,
    row_profiles,
)

B_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
ALPHA_GRID = [0.0, 0.5, 1.0]   # in-stock credit for the flagged hour that still recorded sales
N_TARGETS_PER_SET = 300_000
STOCK_QUANTILE_RANGE = (0.2, 1.0)
N_QUANTILE_KNOTS = 41
W_BINS = [0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0]
LEGACY_MIN_INSTOCK_WEIGHT = 0.25  # the replaced Level-1 rule, reproduced here only for comparison
CHUNK_ROWS = 250_000
COLS = ["store_id", "city_id", "product_id", "first_category_id", "dt", "sale_amount", "hours_sale", "stock_hour6_22_cnt", "hours_stock_status"]


def stockout_hours_per_row(status_col: pd.Series) -> np.ndarray:
    out = np.empty(len(status_col), dtype=np.int16)
    for s in range(0, len(status_col), CHUNK_ROWS):
        out[s : s + CHUNK_ROWS] = np.vstack(status_col.iloc[s : s + CHUNK_ROWS].to_numpy()).sum(axis=1)
    return out


def loo_mean(total: np.ndarray, count: np.ndarray, own: np.ndarray, own_included: np.ndarray) -> np.ndarray:
    """Mean of a series' days excluding the target day when the target is part of the sum."""
    t = total - np.where(own_included, own, 0.0)
    c = count - own_included.astype(np.int64)
    return np.where(c > 0, t / np.maximum(c, 1), np.nan)


def censor(hourly: np.ndarray, stock: np.ndarray) -> dict:
    """Apply a synthetic opening stock to true hourly demand.

    Returns the hourly array and 24h status exactly as the real data would record them: the crossing
    hour sells the remainder of the stock and is flagged stockout (status 1 with positive sales).
    """
    cum = np.cumsum(hourly, axis=1)
    crossed = cum > stock[:, None] + 1e-9
    h_star = np.where(crossed.any(axis=1), crossed.argmax(axis=1), 24)
    hrs = np.arange(24)[None, :]
    rows = np.arange(len(hourly))
    before = np.where(h_star > 0, cum[rows, np.maximum(h_star - 1, 0)], 0.0)
    obs = np.where(hrs < h_star[:, None], hourly, 0.0)
    k = h_star < 24
    obs[rows[k], h_star[k]] = np.maximum(stock - before, 0.0)[k]
    status = (hrs >= h_star[:, None]).astype(np.int8)
    return {"obs": obs, "status": status, "y_total": obs.sum(axis=1), "censored": k}


def error_table(name: str, pred: np.ndarray, truth: np.ndarray, w: np.ndarray) -> dict:
    e = pred - truth
    row = {"method": name, "WAPE%": np.abs(e).sum() / truth.sum() * 100, "WPE%": e.sum() / truth.sum() * 100}
    bins = pd.cut(w, W_BINS, include_lowest=True)
    g = pd.DataFrame({"b": bins, "e": e, "t": truth}).groupby("b", observed=True)
    for interval, sub in g:
        row[f"WPE W{interval.left:.2f}-{interval.right:.2f}"] = sub["e"].sum() / sub["t"].sum() * 100
    return row


def main() -> None:
    print("Loading panel...")
    df = load_panel(COLS)
    df, n_series = filter_dead_series(df)
    attach_store_splits(df)
    profiles, key_to_idx, global_profile, _ = estimate_intraday_profiles(df)

    sale = df["sale_amount"].to_numpy(dtype=np.float64) * SCALE_FACTOR
    cnt = df["stock_hour6_22_cnt"].to_numpy()
    day = df["day_idx"].to_numpy()
    series = np.arange(len(df)) // T_TOTAL
    Y = sale.reshape(n_series, T_TOTAL)
    NS = (cnt == 0).reshape(n_series, T_TOTAL)

    # Prior sums: production prior (d0-89 non-stockout) and the legacy fallback (all 97 days non-stockout)
    in_window = np.arange(T_TOTAL)[None, :] < TRAIN_PERIOD_DAYS
    mu_tr_sum = (Y * NS * in_window).sum(axis=1)
    mu_tr_cnt = (NS & in_window).sum(axis=1)
    mu97_sum = (Y * NS).sum(axis=1)
    mu97_cnt = NS.sum(axis=1)

    # Stock quantile knots per series from non-stockout days (used only to draw synthetic stock)
    qs = np.nanquantile(np.where(NS, Y, np.nan), np.linspace(0, 1, N_QUANTILE_KNOTS), axis=1).T

    print("Finding fully in-stock days (ground truth)...")
    so_hours = stockout_hours_per_row(df["hours_stock_status"])
    candidates = np.flatnonzero(so_hours == 0)
    split = df["split"].astype(str).to_numpy()

    rng = np.random.default_rng(SEED)
    sets = {}
    for set_name, mask in [("tune (train stores)", split[candidates] == "train"), ("report (val+eval stores)", split[candidates] != "train")]:
        pool = candidates[mask]
        sets[set_name] = np.sort(rng.choice(pool, min(N_TARGETS_PER_SET, len(pool)), replace=False))

    results = {}
    for set_name, idx in sets.items():
        s_id = series[idx]
        hourly = np.vstack(df["hours_sale"].iloc[idx].to_numpy()) * SCALE_FACTOR
        truth = hourly.sum(axis=1)
        u = rng.uniform(*STOCK_QUANTILE_RANGE, len(idx)) * (N_QUANTILE_KNOTS - 1)
        lo = np.floor(u).astype(int)
        hi = np.minimum(lo + 1, N_QUANTILE_KNOTS - 1)
        stock = qs[s_id, lo] * (1 - (u - lo)) + qs[s_id, hi] * (u - lo)
        c = censor(hourly, stock)

        own_in_tr = day[idx] < TRAIN_PERIOD_DAYS  # targets are non-stockout days, so they sit in the prior sum
        mu_tr = loo_mean(mu_tr_sum[s_id], mu_tr_cnt[s_id], truth, own_in_tr)
        mu97 = loo_mean(mu97_sum[s_id], mu97_cnt[s_id], truth, np.ones(len(idx), dtype=bool))
        prof = row_profiles(df["first_category_id"].to_numpy()[idx], df["is_weekend"].to_numpy()[idx], profiles, key_to_idx, global_profile)

        keep = c["censored"] & np.isfinite(mu_tr) & np.isfinite(mu97)
        obs, status, prof_k, t, mu_k = c["obs"][keep], c["status"][keep], prof[keep], truth[keep], mu_tr[keep]
        y_total = c["y_total"][keep]
        _, w_strict = observed_inputs(status, obs, prof_k, 0.0)   # bins always use the strict W
        print(f"\n[{set_name}] targets={len(idx):,}, censored & usable={int(keep.sum()):,} ({keep.mean() * 100:.1f}%), "
              f"true mean on censored={t.mean():.2f}, observed mean={y_total.mean():.2f}")

        legacy = np.where(w_strict >= LEGACY_MIN_INSTOCK_WEIGHT, y_total / np.maximum(w_strict, 1e-9), np.maximum(y_total, mu97[keep]))
        rows = [error_table("observed sales (no recovery)", y_total, t, w_strict),
                error_table("legacy Level-1 (Y/W, 0.25, fallback)", legacy, t, w_strict)]
        preds = {}
        for alpha in ALPHA_GRID:
            y, w = observed_inputs(status, obs, prof_k, alpha)
            for b in B_GRID:
                name = f"EB alpha={alpha} b={b}"
                preds[(alpha, b)] = eb_recover(y, w, mu_k, b)
                rows.append(error_table(name, preds[(alpha, b)], t, w_strict))
        results[set_name] = {"rows": rows, "preds": preds, "t": t, "w": w_strict, "y_total": y_total}

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 20)
    tune = results["tune (train stores)"]
    eb_rows = [r for r in tune["rows"] if r["method"].startswith("EB ")]
    best = min(eb_rows, key=lambda r: r["WAPE%"])
    alpha_star = float(best["method"].split("alpha=")[1].split()[0])
    b_star = float(best["method"].split("b=")[1])
    print("\n" + "=" * 110)
    print("TUNE SET (train stores) — (alpha, b) selected here by minimum WAPE on censored days")
    print("=" * 110)
    print(pd.DataFrame(tune["rows"]).round(2).to_string(index=False))
    print(f"\n>>> selected SALES_HOUR_CREDIT_ALPHA = {alpha_star}, PRIOR_STRENGTH_B = {b_star}")

    rep = results["report (val+eval stores)"]
    t, w, y_total = rep["t"], rep["w"], rep["y_total"]
    keep_names = {"observed sales (no recovery)", "legacy Level-1 (Y/W, 0.25, fallback)"}
    report = [r for r in rep["rows"] if r["method"] in keep_names]
    for alpha in ALPHA_GRID:  # selected b, every alpha = sensitivity to the flag convention
        report.append(error_table(f"EB alpha={alpha} b={b_star}" + ("  <= selected" if alpha == alpha_star else ""), rep["preds"][(alpha, b_star)], t, w))
    report.append(error_table(f"EB alpha={alpha_star} b={b_star} floored at observed", np.maximum(rep["preds"][(alpha_star, b_star)], y_total), t, w))
    print("\n" + "=" * 110)
    print("REPORT SET (val + eval stores, never used for selection) — censored days only")
    print("=" * 110)
    print(pd.DataFrame(report).round(2).to_string(index=False))
    share = pd.Series(pd.cut(w, W_BINS, include_lowest=True)).value_counts(normalize=True).sort_index() * 100
    print("\nShare of censored report days per W bin (%): " + ", ".join(f"{iv.left:.2f}-{iv.right:.2f}: {v:.1f}" for iv, v in share.items()))


if __name__ == "__main__":
    main()
