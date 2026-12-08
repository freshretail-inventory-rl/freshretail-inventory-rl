"""Date-bounded FreshRetailNet replay scenarios and causal warmup statistics."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .env import EPISODE_DAYS, WARMUP_DAYS, Scenario, ScenarioKey


PAIR_COLUMNS = ["store_id", "product_id"]
CALENDAR_COLUMNS = ["dow", "holiday_flag", "discount", "activity_flag"]
SALES_COLUMNS = [
    *PAIR_COLUMNS, "first_category_id", "split", "day_idx",
    "stock_hour6_22_cnt", "sale_qty",
]
REPLAY_COLUMNS = [
    *SALES_COLUMNS, *CALENDAR_COLUMNS, "demand_intraday_int", "fit_days",
]
HISTORY_MIN_DAYS = 7
MAX_LOOKBACK_DAYS = 28
MIN_NON_STOCKOUT_DAYS = 3

# Fit cutoff (inclusive, 1-based), permitted store split, first and last scored start days.
STAGES = {
    "train": (49, "train", 15, 36),
    "validation": (49, "train", 57, 57),
    "refit": (70, "train", 15, 57),
    "final": (70, "train", 78, 78),
    "unseen": (70, "eval", 78, 78),
    "unseen_val": (70, "val", 78, 78),
    # v1 control window (scripts/run_v1_controls.py): train on days 1-35, evaluate on days 43-56.
    "train_35": (35, "train", 15, 22),
    "early_43": (35, "train", 43, 43),
}


def _validate_columns(frame: pd.DataFrame, required: list[str]) -> None:
    if not frame.columns.is_unique:
        raise ValueError("Replay column names must be unique")
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing replay columns: {', '.join(sorted(missing))}")


def _pair_index(frame: pd.DataFrame) -> pd.MultiIndex:
    pairs = frame[PAIR_COLUMNS].drop_duplicates()
    return pd.MultiIndex.from_frame(pairs)


def _daily_sales(
    frame: pd.DataFrame, start: int, pairs: pd.MultiIndex, categories: np.ndarray
) -> pd.Series:
    # In zero-based day_idx, the warmup starts at start - 8.
    stop = start - WARMUP_DAYS - 1
    days = frame["day_idx"].to_numpy()
    in_history = (days >= max(0, stop - MAX_LOOKBACK_DAYS)) & (days < stop)
    history = frame.loc[in_history & frame["stock_hour6_22_cnt"].eq(0), SALES_COLUMNS]
    own = history.groupby(PAIR_COLUMNS, observed=True)["sale_qty"].agg(["mean", "size"])
    own_mean = own["mean"].where(own["size"] >= MIN_NON_STOCKOUT_DAYS).reindex(pairs)
    train = history.loc[history["split"].eq("train")]
    # An unavailable estimate stays missing until a scenario requests it. Actual
    # observed zero sales remains a valid estimate.
    global_mean = float(train["sale_qty"].mean()) if not train.empty else np.nan
    sku_means = train.groupby("product_id", observed=True)["sale_qty"].mean()
    category_means = train.groupby("first_category_id", observed=True)["sale_qty"].mean()
    by_sku = sku_means.reindex(pairs.get_level_values("product_id")).to_numpy()
    by_category = category_means.reindex(categories).to_numpy()
    fallback = np.where(np.isnan(by_sku), by_category, by_sku)
    fallback = np.where(np.isnan(fallback), global_mean, fallback)
    return own_mean.fillna(pd.Series(fallback, index=pairs)).rename("daily_sales")


def fit_daily_sales(frame: pd.DataFrame, start: int) -> pd.Series:
    """Estimate pre-warmup daily sales by pair. NaN means no usable history."""
    _validate_columns(frame, SALES_COLUMNS)
    if not isinstance(start, (int, np.integer)) or start <= WARMUP_DAYS:
        raise ValueError("start must be a 1-indexed scored day after the warmup")
    pairs = _pair_index(frame)
    categories = frame.groupby(PAIR_COLUMNS, observed=True)["first_category_id"].first()
    return _daily_sales(frame, int(start), pairs, categories.reindex(pairs).to_numpy())


class ScenarioSource:
    """Index a replay table once and sample pairs and their eligible starts uniformly."""

    def __init__(self, frame: pd.DataFrame, stage: str):
        if stage not in STAGES:
            raise ValueError(f"Unknown replay stage {stage!r}; expected one of {tuple(STAGES)}")
        fit_days, split, first, last = STAGES[stage]
        _validate_columns(frame, REPLAY_COLUMNS)
        if frame.empty or not frame["fit_days"].eq(fit_days).fillna(False).all():
            raise ValueError(f"{stage} requires replay fitted on days 1..{fit_days}")
        self.starts = tuple(range(first, last + 1))
        self._start_columns = {start: col for col, start in enumerate(self.starts)}

        # Keep the complete stage input for date-specific training-store fallback
        # means, while keeping copies of only the columns used during reset.
        self._sales_frame = frame[SALES_COLUMNS]
        self._validate_values(frame)

        codes = frame.groupby(PAIR_COLUMNS, sort=True, observed=True).ngroup().to_numpy()
        group_codes, first_rows = np.unique(codes, return_index=True)
        pair_rows = frame.iloc[first_rows]
        self._pairs = pd.MultiIndex.from_frame(pair_rows[PAIR_COLUMNS])
        self._categories = pair_rows["first_category_id"].to_numpy()
        if not np.array_equal(self._categories[codes], frame["first_category_id"].to_numpy()):
            raise ValueError("Product category changes within a replay series")
        self._pair_positions = dict(zip(self._pairs, group_codes, strict=True))

        days = frame["day_idx"].to_numpy()
        self._rows = np.full((len(self._pairs), int(days.max()) + 1), -1, dtype=np.int32)
        self._rows[codes, days] = np.arange(len(frame), dtype=np.int32)
        if np.count_nonzero(self._rows >= 0) != len(frame):
            raise ValueError("Duplicate store/product/day in replay panel")

        # A start is eligible only when all seven past dates, seven warmup dates
        # and fourteen scored dates are present for the same store and SKU.
        required = HISTORY_MIN_DAYS + WARMUP_DAYS + EPISODE_DAYS
        presence = np.zeros((len(self._pairs), self._rows.shape[1] + 1), dtype=np.int16)
        np.cumsum(self._rows >= 0, axis=1, dtype=np.int16, out=presence[:, 1:])
        matching_split = pair_rows["split"].eq(split).to_numpy()
        self._eligible = np.zeros((len(self._pairs), len(self.starts)), dtype=bool)
        for col, start in enumerate(self.starts):
            begin = start - WARMUP_DAYS - HISTORY_MIN_DAYS - 1
            end = start + EPISODE_DAYS - 1
            if end <= self._rows.shape[1]:
                self._eligible[:, col] = matching_split & (
                    presence[:, end] - presence[:, begin] == required
                )
        self._eligible_pairs = np.flatnonzero(self._eligible.any(axis=1))
        if not self._eligible_pairs.size:
            raise ValueError(f"No complete {stage} scenarios in the replay table")

        self._demand = frame["demand_intraday_int"].to_numpy()
        self._calendar = frame[CALENDAR_COLUMNS].to_numpy(dtype=np.float32)
        self._sales_cache: dict[int, np.ndarray] = {}

    @classmethod
    def from_parquet(cls, path: str | Path, stage: str) -> "ScenarioSource":
        """Read the stage's scored rows and eligible history for fallback statistics."""
        if stage not in STAGES:
            raise ValueError(f"Unknown replay stage {stage!r}; expected one of {tuple(STAGES)}")
        _, split, _, last = STAGES[stage]
        filters = [
            ("day_idx", "<", last + EPISODE_DAYS - 1),
            ("split", "in", sorted({"train", split})),
        ]
        return cls(pd.read_parquet(path, columns=REPLAY_COLUMNS, filters=filters), stage)

    @staticmethod
    def _validate_values(frame: pd.DataFrame) -> None:
        for column in (*PAIR_COLUMNS, "first_category_id", "day_idx", "demand_intraday_int"):
            if not pd.api.types.is_integer_dtype(frame[column]) or frame[column].isna().any():
                raise ValueError(f"Replay column {column} must contain integers")
        if not frame["day_idx"].between(0, 96).all():
            raise ValueError("Replay day_idx must be zero-based and within the 97-day panel")
        for column in ("demand_intraday_int", "sale_qty", "first_category_id"):
            values = frame[column].to_numpy()
            if not (np.isfinite(values).all() and (values >= 0).all()):
                raise ValueError(f"Replay column {column} must be finite and nonnegative")
        if not frame["dow"].isin(range(7)).all():
            raise ValueError("Replay dow must be an integer from 0 to 6")
        for column in ("holiday_flag", "activity_flag"):
            if not frame[column].isin((0, 1)).all():
                raise ValueError(f"Replay column {column} must be binary")
        if not np.isfinite(frame["discount"].to_numpy(dtype=np.float32)).all():
            raise ValueError("Replay discount values must be finite")
        if not frame["stock_hour6_22_cnt"].isin(range(25)).all():
            raise ValueError("Replay stock_hour6_22_cnt must be an integer from 0 to 24")
        if not frame["split"].isin(("train", "val", "eval")).all():
            raise ValueError("Replay split must be train, val or eval")
        if frame[["store_id", "split"]].drop_duplicates()["store_id"].duplicated().any():
            raise ValueError("A replay store cannot belong to multiple splits")

    def __len__(self) -> int:
        return int(np.count_nonzero(self._eligible))

    def keys(self) -> Iterator[ScenarioKey]:
        for pair in self._eligible_pairs:
            store, product = self._pairs[pair]
            for col in np.flatnonzero(self._eligible[pair]):
                yield int(store), int(product), self.starts[col]

    def get(self, key: ScenarioKey) -> Scenario:
        store, product, start = key
        pair = self._pair_positions.get((store, product))
        col = self._start_columns.get(start)
        if pair is None or col is None or not self._eligible[pair, col]:
            raise KeyError(key)
        start = self.starts[col]
        if start not in self._sales_cache:
            self._sales_cache[start] = _daily_sales(
                self._sales_frame, start, self._pairs, self._categories
            ).to_numpy()
        daily_sales = self._sales_cache[start][pair]
        if not np.isfinite(daily_sales):
            raise ValueError(f"No historical non-stockout sales for scenario {key}")
        rows = self._rows[pair, start - WARMUP_DAYS - 1 : start + EPISODE_DAYS - 1]
        return Scenario(
            key=(int(store), int(product), int(start)),
            demand=self._demand[rows],
            calendar=self._calendar[rows],
            category=int(self._categories[pair]),
            daily_sales=float(daily_sales),
        )

    @property
    def categories(self) -> tuple[int, ...]:
        """Category vocabulary for the eligible pairs in this stage."""
        return tuple(map(int, np.unique(self._categories[self._eligible_pairs])))

    def sample_key(self, rng: np.random.Generator) -> ScenarioKey:
        pair = int(rng.choice(self._eligible_pairs))
        starts = np.flatnonzero(self._eligible[pair])
        col = int(rng.choice(starts))
        store, product = self._pairs[pair]
        return int(store), int(product), self.starts[col]

    def sample(self, rng: np.random.Generator) -> Scenario:
        return self.get(self.sample_key(rng))
