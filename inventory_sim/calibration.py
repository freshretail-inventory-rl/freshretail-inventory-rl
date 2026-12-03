"""Leak-free promo lift calibration from historical training observations."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EnvConfig
from .scenarios import _validate_columns


CALIBRATION_COLUMNS = [
    "split",
    "day_idx",
    "store_id",
    "product_id",
    "first_category_id",
    "stock_hour6_22_cnt",
    "sale_qty",
    "activity_flag",
    "discount",
]
PROMO_DISCOUNT_THRESHOLD = 0.92
MIN_SERIES_MEAN_SALES = 1.0


def _validate_fit_days(fit_days: int) -> int:
    if isinstance(fit_days, (bool, np.bool_)) or not isinstance(fit_days, Integral) or fit_days < 1:
        raise ValueError("fit_days must be an integer >= 1")
    return int(fit_days)


def fit_category_promo_lifts(
    frame: pd.DataFrame,
    fit_days: int,
    *,
    prior_strength: float = 50.0,
    min_lift: float = 1.10,
    max_lift: float = 2.00,
) -> dict[int, float]:
    """Estimate empirical-Bayes shrunk category promo lifts using strictly causal train rows."""
    cutoff = _validate_fit_days(fit_days)
    if not np.isfinite(prior_strength) or prior_strength < 0.0:
        raise ValueError("prior_strength must be finite and nonnegative")
    if not (np.isfinite(min_lift) and np.isfinite(max_lift) and 0.0 < min_lift <= max_lift):
        raise ValueError("min_lift and max_lift must satisfy 0 < min_lift <= max_lift")
    _validate_columns(frame, CALIBRATION_COLUMNS)

    mask = (
        (frame["split"] == "train")
        & (frame["day_idx"] < cutoff)
        & (frame["stock_hour6_22_cnt"] == 0)
    )
    filtered = frame.loc[mask, CALIBRATION_COLUMNS]
    if filtered.empty:
        return {}

    series_mean = filtered.groupby(["store_id", "product_id"], observed=True)["sale_qty"].transform("mean")
    usable = filtered.loc[series_mean >= MIN_SERIES_MEAN_SALES].copy()
    if usable.empty:
        return {}

    usable["rel_sales"] = usable["sale_qty"] / series_mean.loc[usable.index]
    usable["is_promo"] = (usable["activity_flag"] == 1) | (usable["discount"] < PROMO_DISCOUNT_THRESHOLD)

    promo_rel = usable.loc[usable["is_promo"], "rel_sales"]
    non_promo_rel = usable.loc[~usable["is_promo"], "rel_sales"]
    if not promo_rel.empty and not non_promo_rel.empty:
        non_promo_mean = float(non_promo_rel.mean())
        global_ratio = float(promo_rel.mean()) / non_promo_mean if non_promo_mean > 0.0 else 1.0
    else:
        global_ratio = 1.0

    lifts: dict[int, float] = {}
    for cat, group in usable.groupby("first_category_id", observed=True, sort=True):
        cat_promo = group.loc[group["is_promo"], "rel_sales"]
        cat_non_promo = group.loc[~group["is_promo"], "rel_sales"]
        n_promo = len(cat_promo)
        if n_promo > 0 and not cat_non_promo.empty:
            cat_non_promo_mean = float(cat_non_promo.mean())
            cat_ratio = (
                float(cat_promo.mean()) / cat_non_promo_mean
                if cat_non_promo_mean > 0.0
                else global_ratio
            )
        else:
            cat_ratio = global_ratio

        denom = n_promo + prior_strength
        shrunk = (n_promo * cat_ratio + prior_strength * global_ratio) / denom if denom > 0.0 else cat_ratio
        lifts[int(cat)] = float(np.clip(shrunk, min_lift, max_lift))

    return dict(sorted(lifts.items()))


def calibrate_env_config(
    config: EnvConfig,
    frame_or_path: pd.DataFrame | str | Path,
    fit_days: int,
) -> EnvConfig:
    """Fit category promo lifts from a replay DataFrame or file and attach them to config."""
    cutoff = _validate_fit_days(fit_days)
    if isinstance(frame_or_path, (str, Path)):
        path = Path(frame_or_path)
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, usecols=CALIBRATION_COLUMNS)
        else:
            frame = pd.read_parquet(
                path,
                columns=CALIBRATION_COLUMNS,
                filters=[("split", "==", "train"), ("day_idx", "<", cutoff)],
            )
    elif isinstance(frame_or_path, pd.DataFrame):
        frame = frame_or_path
    else:
        raise TypeError("frame_or_path must be a DataFrame, str, or Path")

    lifts = fit_category_promo_lifts(frame, cutoff)
    return config.with_category_promo_lifts(lifts)
