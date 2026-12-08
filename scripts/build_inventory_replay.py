"""Build an inventory replay with demand recovery fitted on an allowed training prefix."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .build_processed_dataset import (
    CHUNK_ROWS,
    OUT_DIR,
    SCALE_FACTOR,
    SEED,
    T_TOTAL,
    eb_recover,
    load_panel,
    observed_inputs,
    row_profiles,
)

PAIR = ["store_id", "product_id"]
CATEGORY = "first_category_id"
RAW_COLUMNS = [
    "city_id", *PAIR, CATEGORY, "dt", "sale_amount", "stock_hour6_22_cnt",
    "hours_sale", "hours_stock_status", "holiday_flag", "activity_flag", "discount",
]
OUTPUT_COLUMNS = [
    "city_id", *PAIR, CATEGORY, "dt", "split", "day_idx", "dow", "holiday_flag",
    "activity_flag", "discount", "sale_qty", "stock_hour6_22_cnt", "demand_intraday_int",
    "fit_days",
]
ALPHAS = (0.0, 0.5, 1.0)
STRENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0)
CALIBRATION_DAYS = 7


@dataclass(frozen=True)
class RecoveryParameters:
    alpha: float
    b: float
    censored_targets: int
    wape: float | None


def _train_prefix(df: pd.DataFrame, fit_days: int) -> np.ndarray:
    if fit_days < 1:
        raise ValueError("fit_days must be positive")
    return ((df["split"] == "train") & (df["day_idx"] < fit_days)).to_numpy()


def _predict_priors(df: pd.DataFrame, rows: pd.DataFrame, fit_days: int) -> np.ndarray:
    prefix = _train_prefix(df, fit_days)
    if not prefix.any():
        raise ValueError("No training rows inside the fitting prefix")
    uncensored = df.loc[prefix & df["stock_hour6_22_cnt"].eq(0), [*PAIR, CATEGORY, "sale_qty"]]
    if uncensored.empty:
        # Still permit an entirely censored or all-zero training prefix.
        return np.full(len(rows), df.loc[prefix, "sale_qty"].mean(), dtype=np.float64)

    series_mean = uncensored.groupby(PAIR)["sale_qty"].mean()
    location = pd.MultiIndex.from_frame(rows[PAIR])
    local_means = series_mean.reindex(location).to_numpy()
    sku_means = rows["product_id"].map(uncensored.groupby("product_id")["sale_qty"].mean()).to_numpy()
    category_means = rows[CATEGORY].map(uncensored.groupby(CATEGORY)["sale_qty"].mean()).to_numpy()
    priors = np.where(np.isnan(local_means), sku_means, local_means)
    priors = np.where(np.isnan(priors), category_means, priors)
    return np.where(np.isnan(priors), uncensored["sale_qty"].mean(), priors).astype(np.float64)


def fit_priors(df: pd.DataFrame, fit_days: int) -> np.ndarray:
    """Return a prior per row using training-store dates only."""
    return _predict_priors(df, df, fit_days)


def fit_profiles(df: pd.DataFrame, fit_days: int) -> tuple[np.ndarray, dict, np.ndarray]:
    """Fit category/weekend shares in chunks to bound temporary 24-hour arrays."""
    use = _train_prefix(df, fit_days) & df["stock_hour6_22_cnt"].eq(0)
    source = df.loc[use, [CATEGORY, "is_weekend", "hours_sale"]]
    group_codes, groups = pd.factorize(pd.MultiIndex.from_frame(
        source[[CATEGORY, "is_weekend"]]), sort=True)
    totals = np.zeros((len(groups), 24), dtype=np.float64)
    for start in range(0, len(source), CHUNK_ROWS):
        end = start + CHUNK_ROWS
        hourly = np.stack(source["hours_sale"].iloc[start:end].to_numpy())
        np.add.at(totals, group_codes[start:end], hourly)

    overall = totals.sum(axis=0)
    overall = overall / overall.sum() if overall.sum() > 0 else np.full(24, 1 / 24)
    if not len(groups):
        return overall[None, :], {}, overall
    denominators = totals.sum(axis=1, keepdims=True)
    profiles = np.divide(totals, denominators, out=np.broadcast_to(overall, totals.shape).copy(),
                         where=denominators > 0)
    return profiles, {key: index for index, key in enumerate(groups)}, overall


def _synthetic_stock(df: pd.DataFrame, targets: pd.DataFrame, fallback: np.ndarray,
                     inner_days: int, rng: np.random.Generator) -> np.ndarray:
    """Draw per-series historical sales quantiles from the earlier training prefix."""
    use = _train_prefix(df, inner_days) & df["stock_hour6_22_cnt"].eq(0)
    historical = df.loc[use, [*PAIR, "day_idx", "sale_qty"]]
    if historical.empty:
        return fallback * rng.uniform(0.2, 1.0, len(targets))
    history = historical.pivot(index=PAIR, columns="day_idx", values="sale_qty")
    aligned = history.reindex(pd.MultiIndex.from_frame(targets[PAIR])).to_numpy()
    sorted_sales = np.sort(aligned, axis=1)
    counts = np.isfinite(sorted_sales).sum(axis=1)
    position = rng.uniform(0.2, 1.0, len(targets)) * np.maximum(counts - 1, 0)
    low = np.floor(position).astype(int)
    high = np.ceil(position).astype(int)
    rows = np.arange(len(targets))
    fraction = position - low
    stock = (1.0 - fraction) * sorted_sales[rows, low] + fraction * sorted_sales[rows, high]
    return np.where(counts > 0, stock, fallback * rng.uniform(0.2, 1.0, len(targets)))


def select_recovery_parameters(df: pd.DataFrame, fit_days: int,
                               sample_size: int = 30_000) -> RecoveryParameters:
    """Score synthetic censoring on the final week of each allowed fit prefix."""
    inner_days = fit_days - CALIBRATION_DAYS
    if inner_days < 1 or sample_size < 1:
        raise ValueError("Calibration needs an earlier training prefix and a positive sample size")
    mask = _train_prefix(df, fit_days) & df["day_idx"].ge(inner_days)
    candidates = df.loc[mask, [*PAIR, CATEGORY, "is_weekend", "hours_sale", "hours_stock_status"]]
    rng = np.random.default_rng(SEED)
    has_full_stock = np.fromiter((not np.any(status) for status in candidates["hours_stock_status"]),
                                count=len(candidates), dtype=bool)
    pool = np.flatnonzero(has_full_stock)
    if pool.size:
        sampled = np.sort(rng.choice(pool, min(sample_size, pool.size), replace=False))
        targets = candidates.iloc[sampled]
        hourly = np.stack(targets["hours_sale"].to_numpy()) * SCALE_FACTOR
        truth = hourly.sum(axis=1)
        prior = _predict_priors(df, targets, inner_days)
        stock = _synthetic_stock(df, targets, prior, inner_days, rng)
        keep = (truth > 0) & (truth > stock + 1e-9)
        if np.any(keep):
            return _score_parameters(df, targets.iloc[keep], hourly[keep], stock[keep],
                                     prior[keep], inner_days)
    raise ValueError("No informative fully stocked targets for fold-specific recovery calibration")


def _score_parameters(df: pd.DataFrame, targets: pd.DataFrame, hourly: np.ndarray,
                      stock: np.ndarray, prior: np.ndarray, inner_days: int) -> RecoveryParameters:
    profiles, keys, overall = fit_profiles(df, inner_days)
    profile = row_profiles(targets[CATEGORY].to_numpy(), targets["is_weekend"].to_numpy(),
                           profiles, keys, overall)
    cumulative = np.cumsum(hourly, axis=1)
    observed = np.diff(np.minimum(cumulative, stock[:, None]), axis=1, prepend=0.0)
    status = (cumulative > stock[:, None] + 1e-9).astype(np.int8)
    truth = cumulative[:, -1]
    scored = []
    for alpha in ALPHAS:
        y, w = observed_inputs(status, observed, profile, alpha)
        for b in STRENGTHS:
            prediction = np.maximum(eb_recover(y, w, prior, b), stock)
            wape = float(np.abs(prediction - truth).sum() / truth.sum())
            scored.append((wape, alpha, b))
    wape, alpha, b = min(scored)
    return RecoveryParameters(alpha, b, len(hourly), wape)


def build_replay(df: pd.DataFrame, fit_days: int) -> tuple[pd.DataFrame, RecoveryParameters]:
    """Create replay rows, without fitting against the rows used for later evaluation."""
    parameters = select_recovery_parameters(df, fit_days)
    print(f"Selected cutoff {fit_days} recovery parameters: {asdict(parameters)}", flush=True)
    profiles, keys, overall = fit_profiles(df, fit_days)
    prior = fit_priors(df, fit_days)
    demand = df["sale_qty"].to_numpy(dtype=np.float64, copy=True)
    for start in range(0, len(df), CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, len(df))
        status = np.stack(df["hours_stock_status"].iloc[start:end].to_numpy())
        local = np.flatnonzero(status.any(axis=1))
        if local.size:
            positions = start + local
            rows = df.iloc[positions]
            hourly = np.stack(rows["hours_sale"].to_numpy()) * SCALE_FACTOR
            profile = row_profiles(rows[CATEGORY].to_numpy(), rows["is_weekend"].to_numpy(),
                                   profiles, keys, overall)
            y, w = observed_inputs(status[local], hourly, profile, parameters.alpha)
            recovered = eb_recover(y, w, prior[positions], parameters.b)
            demand[positions] = np.maximum(demand[positions], recovered)

    output = df.assign(demand_intraday_int=np.floor(demand + 0.5).astype(np.int32),
                       fit_days=np.int8(fit_days))[OUTPUT_COLUMNS]
    return output, parameters


def _check_panel(df: pd.DataFrame) -> None:
    """Require complete, uniquely positioned dates for all raw store–SKU pairs."""
    if len(df) % T_TOTAL:
        raise ValueError("Raw panel is not composed of complete store–SKU series")
    day = df["day_idx"].to_numpy().reshape(-1, T_TOTAL)
    if not (day == np.arange(T_TOTAL)).all():
        raise ValueError("Expected exactly one row per date in each store–SKU series")
    for name in (*PAIR, CATEGORY):
        values = df[name].to_numpy().reshape(-1, T_TOTAL)
        if not (values == values[:, :1]).all():
            raise ValueError(f"{name} must be constant within each series")


def _write_replay(output: pd.DataFrame, path: Path, fit_days: int,
                  parameters: RecoveryParameters) -> None:
    meta = {"version": 1, "fit_split": "train", "fit_days": fit_days,
            "calibration_days": CALIBRATION_DAYS, **asdict(parameters)}
    table = pa.Table.from_pandas(output, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b"inventory_replay"] = json.dumps(meta, sort_keys=True).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet") as temp:
        pq.write_table(table.replace_schema_metadata(metadata), temp.name)
        # Publish only complete outputs and fail if another build already owns this path.
        os.link(temp.name, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-days", type=int, required=True, choices=(35, 49, 70))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or OUT_DIR / f"inventory_replay_{args.fit_days}.parquet"
    if output.exists() or output.is_symlink():
        parser.error(f"output already exists: {output}")

    print("Loading complete raw panel and canonical store splits", flush=True)
    df = load_panel(RAW_COLUMNS)
    _check_panel(df)
    mapping = pd.read_parquet(OUT_DIR / "store_splits.parquet")
    df["split"] = df["store_id"].map(mapping.set_index("store_id")["split"]).astype("category")
    if df["split"].isna().any():
        raise ValueError("Canonical store split is missing at least one raw store")
    df["sale_qty"] = (df["sale_amount"] * SCALE_FACTOR).astype(np.float32)
    replay, parameters = build_replay(df, args.fit_days)
    _write_replay(replay, output, args.fit_days, parameters)
    print(f"Wrote {len(replay):,} rows to {output}", flush=True)


if __name__ == "__main__":
    main()
