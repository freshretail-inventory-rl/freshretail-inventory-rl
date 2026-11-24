"""Split & Dependence Diagnostics EDA for FreshRetailNet-50K.

Tests 3 statistical pillars to evaluate candidate Train / Val / Eval split strategies:
1. Cross-sectional dependence (Variance decomposition / ICC + pairwise residual correlations).
2. Temporal drift across the 97-day span (spring -> early summer).
3. Candidate split comparison:
   - Adversarial Validation AUC (Covariate shift P(X))
   - Max Feature PSI
   - P(Y|X) conditional slope stability (Concept drift)
   - Cross-split Residual Drift (GBDT trained on Train, evaluated on Train-CV vs Val vs Eval)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold

# Single source of truth for the dead-series threshold and the store split algorithm,
# so the diagnosed split is exactly the one written to data/processed/store_splits.parquet.
from build_processed_dataset import MIN_SERIES_MEAN_RAW, SEED, assign_stratified_store_splits


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "freshretailnet-50k" / "data"
PROCESSED_DIR = ROOT / "data" / "processed"

N_SERIES_RAW = 50_000
T_TOTAL = 97
N_NULL_SPLITS = 10          # alternative city-stratified store splits forming the null distribution
NULL_SEED_OFFSET = 1_000    # null seeds = SEED + NULL_SEED_OFFSET + k (never equal to SEED)
COLLINEAR_CORR = 0.99       # |corr| above which two slope features are reported as non-identifiable

# Independent RNG streams per purpose, so editing one pillar never changes another pillar's draws.
RNG_PAIRS = np.random.default_rng(SEED)
RNG_SPLITS = np.random.default_rng(SEED + 1)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two 1D arrays."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        # Discrete / binary feature
        vals = np.union1d(np.unique(expected), np.unique(actual))
        e_cnt = np.array([(expected == v).mean() for v in vals])
        a_cnt = np.array([(actual == v).mean() for v in vals])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        e_cnt = np.histogram(expected, bins=edges)[0] / len(expected)
        a_cnt = np.histogram(actual, bins=edges)[0] / len(actual)
    eps = 1e-6
    e_cnt = np.clip(e_cnt, eps, None)
    a_cnt = np.clip(a_cnt, eps, None)
    return float(np.sum((a_cnt - e_cnt) * np.log(a_cnt / e_cnt)))


def variance_explained(df: pd.DataFrame, target_col: str, group_col: str) -> float:
    """One-way ANOVA R^2 (between-group variance / total variance)."""
    y = df[target_col].to_numpy(dtype=np.float64)
    grand_mean = y.mean()
    ss_tot = np.sum((y - grand_mean) ** 2)
    if ss_tot <= 0:
        return 0.0
    g_stats = df.groupby(group_col)[target_col].agg(["count", "mean"])
    ss_between = np.sum(g_stats["count"] * (g_stats["mean"] - grand_mean) ** 2)
    return float(ss_between / ss_tot)


def pairwise_corr_sample(
    mat: np.ndarray, pairs: list[tuple[int, int]], min_valid: int = 20
) -> tuple[float, float, int]:
    """Mean and median Pearson correlation across sampled pairs of series rows."""
    corrs = []
    for i, j in pairs:
        a = mat[i]
        b = mat[j]
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() < min_valid:
            continue
        av = a[valid]
        bv = b[valid]
        if av.std() < 1e-9 or bv.std() < 1e-9:
            continue
        corrs.append(float(np.corrcoef(av, bv)[0, 1]))
    if not corrs:
        return np.nan, np.nan, 0
    return float(np.mean(corrs)), float(np.median(corrs)), len(corrs)


def ols_slopes(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast OLS coefficients with intercept."""
    Xd = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return beta


def split_sets(split_df: pd.DataFrame) -> tuple[set, set, set]:
    """store_id sets for (train, val, eval) from a store_id -> split mapping."""
    return tuple(set(split_df.loc[split_df["split"] == s, "store_id"].tolist()) for s in ("train", "val", "eval"))


def load_canonical_store_splits(store_meta: pd.DataFrame) -> tuple[set, set, set]:
    """Load data/processed/store_splits.parquet and fail loudly if it no longer matches the algorithm."""
    canon = pd.read_parquet(PROCESSED_DIR / "store_splits.parquet")
    regen = assign_stratified_store_splits(store_meta, seed=SEED)
    a = canon[["store_id", "split"]].sort_values("store_id").reset_index(drop=True)
    b = regen[["store_id", "split"]].sort_values("store_id").reset_index(drop=True)
    if not (len(a) == len(b) and (a["store_id"].to_numpy() == b["store_id"].to_numpy()).all()
            and (a["split"].astype(str).to_numpy() == b["split"].astype(str).to_numpy()).all()):
        raise RuntimeError(
            "store_splits.parquet does not match assign_stratified_store_splits(seed=SEED); "
            "re-run build_processed_dataset.py before diagnosing."
        )
    print(f"Canonical store split verified: {len(a)} stores, " + ", ".join(f"{s}={int((a['split'] == s).sum())}" for s in ("train", "val", "eval")))
    return split_sets(canon)


def summarize_against_null(observed: float, null_values: np.ndarray) -> str:
    """Describe where the canonical split's metric sits relative to the null distribution.

    `null_values` holds the same metric for N_NULL_SPLITS alternative city-stratified store splits.
    Return a one-line string that tells a reader whether `observed` is typical or unusual.
    """
    null_mean = float(null_values.mean())
    null_sd = float(null_values.std(ddof=1))
    z = (observed - null_mean) / null_sd if null_sd > 0 else float("nan")
    # Two-sided empirical p (+1 correction): share of null splits at least as far from the null mean.
    dev = abs(observed - null_mean)
    p_emp = (1 + int(np.sum(np.abs(null_values - null_mean) >= dev))) / (len(null_values) + 1)
    return f"null {null_mean:+9.4f} ± {null_sd:.4f} | z = {z:+5.2f} | p_emp = {p_emp:.2f}"


def evaluate_split(
    name: str,
    df: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    eval_mask: np.ndarray,
    feat_cols: list[str],
    target_col: str = "rel_sale",
    max_samples: int = 80_000,
    subsample_seed: int = SEED,
) -> dict:
    """Evaluate Covariate Shift (Adv AUC, PSI) and Concept Drift (Slopes, Residual Drift).

    Every call draws its subsample from a fresh RNG with the same seed, so differences between
    splits come from the split itself, not from where the shared RNG stream happened to be.
    """
    rng = np.random.default_rng(subsample_seed)
    tr_idx = np.flatnonzero(train_mask)
    va_idx = np.flatnonzero(val_mask)
    ev_idx = np.flatnonzero(eval_mask)

    # Subsample for speed while keeping statistical precision
    if len(tr_idx) > max_samples:
        tr_idx = rng.choice(tr_idx, max_samples, replace=False)
    if len(va_idx) > max_samples // 2:
        va_idx = rng.choice(va_idx, max_samples // 2, replace=False)
    if len(ev_idx) > max_samples // 2:
        ev_idx = rng.choice(ev_idx, max_samples // 2, replace=False)

    X_tr = df.iloc[tr_idx][feat_cols].to_numpy(dtype=np.float32)
    y_tr = df.iloc[tr_idx][target_col].to_numpy(dtype=np.float32)
    X_va = df.iloc[va_idx][feat_cols].to_numpy(dtype=np.float32)
    y_va = df.iloc[va_idx][target_col].to_numpy(dtype=np.float32)
    X_ev = df.iloc[ev_idx][feat_cols].to_numpy(dtype=np.float32)
    y_ev = df.iloc[ev_idx][target_col].to_numpy(dtype=np.float32)

    # 1. Adversarial Validation (Train vs Eval, balanced subsample)
    n_adv = min(len(X_tr), len(X_ev), 30_000)
    Xa = np.vstack([X_tr[:n_adv], X_ev[:n_adv]])
    ya = np.concatenate([np.zeros(n_adv, dtype=np.int32), np.ones(n_adv, dtype=np.int32)])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros(len(ya), dtype=np.float64)
    for fit_i, pred_i in skf.split(Xa, ya):
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=42)
        clf.fit(Xa[fit_i], ya[fit_i])
        oof[pred_i] = clf.predict_proba(Xa[pred_i])[:, 1]
    adv_auc = float(roc_auc_score(ya, oof))

    # 2. Max PSI across features
    psis = {col: compute_psi(X_tr[:, i], X_ev[:, i]) for i, col in enumerate(feat_cols)}
    top_psi_col = max(psis, key=psis.get)
    max_psi = psis[top_psi_col]

    # 3. P(Y|X) Slope stability (standardized X so slope diffs are comparable)
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
    b_tr = ols_slopes((X_tr - mu) / sd, y_tr)[1:]
    b_ev = ols_slopes((X_ev - mu) / sd, y_ev)[1:]
    slope_diffs = np.abs(b_tr - b_ev)
    max_slope_diff = float(slope_diffs.max())
    max_slope_feat = feat_cols[int(np.argmax(slope_diffs))]

    # 4. Residual Drift (GBDT trained on Train -> compare Train-3fold-CV vs Val vs Eval)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    oof_reg = np.zeros(len(y_tr), dtype=np.float64)
    for fit_i, pred_i in kf.split(X_tr):
        reg = HistGradientBoostingRegressor(max_depth=5, max_iter=80, random_state=42)
        reg.fit(X_tr[fit_i], y_tr[fit_i])
        oof_reg[pred_i] = reg.predict(X_tr[pred_i])
    mae_tr_cv = float(mean_absolute_error(y_tr, oof_reg))

    reg_full = HistGradientBoostingRegressor(max_depth=5, max_iter=80, random_state=42)
    reg_full.fit(X_tr, y_tr)
    pred_va = reg_full.predict(X_va)
    pred_ev = reg_full.predict(X_ev)
    mae_va = float(mean_absolute_error(y_va, pred_va))
    mae_ev = float(mean_absolute_error(y_ev, pred_ev))
    bias_ev = float(np.mean(y_ev - pred_ev))

    return {
        "split": name,
        "adv_auc": adv_auc,
        "max_psi": max_psi,
        "top_psi_feat": top_psi_col,
        "max_slope_diff": max_slope_diff,
        "max_slope_feat": max_slope_feat,
        "mae_tr_cv": mae_tr_cv,
        "mae_va": mae_va,
        "mae_ev": mae_ev,
        "mae_gap_pct": (mae_ev / mae_tr_cv - 1.0) * 100.0,
        "bias_ev": bias_ev,
    }


def main() -> None:
    cols = [
        "city_id",
        "store_id",
        "first_category_id",
        "product_id",
        "dt",
        "sale_amount",
        "stock_hour6_22_cnt",
        "discount",
        "holiday_flag",
        "activity_flag",
        "avg_temperature",
    ]
    print("Loading train + eval parquet (97 days)...")
    tr = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols)
    ev = pd.read_parquet(DATA_DIR / "eval.parquet", columns=cols)
    df = pd.concat([tr, ev], ignore_index=True)
    del tr, ev

    # Sort cleanly into (50000, 97)
    df["dt_ts"] = pd.to_datetime(df["dt"])
    min_dt = df["dt_ts"].min()
    df["day_idx"] = (df["dt_ts"] - min_dt).dt.days.astype(np.int16)
    df["dow"] = df["dt_ts"].dt.day_of_week.astype(np.int8)
    df["is_weekend"] = (df["dow"] >= 5).astype(np.int8)
    df = df.sort_values(["store_id", "product_id", "day_idx"], kind="mergesort").reset_index(drop=True)

    t_total = T_TOTAL
    assert len(df) == N_SERIES_RAW * t_total

    # Drop dead series BEFORE any normalization. Series whose non-stockout mean is ~0 but which
    # sell on stockout days previously produced rel_sale up to ~2e6 via a 1e-6 denominator floor,
    # which corrupted the lag features, the Pillar 2 slopes and every MaxΔβ in Pillar 3.
    sales_raw = df["sale_amount"].to_numpy(dtype=np.float32).reshape(N_SERIES_RAW, t_total)
    no_so_raw = df["stock_hour6_22_cnt"].to_numpy(dtype=np.int16).reshape(N_SERIES_RAW, t_total) == 0
    ns_mean_raw = (sales_raw * no_so_raw).sum(axis=1) / np.maximum(no_so_raw.sum(axis=1), 1)
    keep_series = ns_mean_raw >= MIN_SERIES_MEAN_RAW
    df = df.loc[np.repeat(keep_series, t_total)].reset_index(drop=True)
    n_series = int(keep_series.sum())
    print(f"Filtered dead series (non-stockout mean < {MIN_SERIES_MEAN_RAW}): kept {n_series:,} / {N_SERIES_RAW:,}")
    del sales_raw, no_so_raw

    # Reshape matrices for fast lag & cross-correlation computation
    sales_mat = df["sale_amount"].to_numpy(dtype=np.float32).reshape(n_series, t_total)
    so_mat = df["stock_hour6_22_cnt"].to_numpy(dtype=np.int16).reshape(n_series, t_total)
    no_so = so_mat == 0

    # Per-series non-stockout mean for relative demand normalization (>= MIN_SERIES_MEAN_RAW by construction)
    series_mean = (sales_mat * no_so).sum(axis=1) / np.maximum(no_so.sum(axis=1), 1)
    assert series_mean.min() >= MIN_SERIES_MEAN_RAW
    rel_mat = sales_mat / series_mean[:, None]

    # Lag features (strictly causal: t-1 and rolling t-7..t-1)
    lag1_mat = np.full_like(rel_mat, np.nan)
    lag1_mat[:, 1:] = rel_mat[:, :-1]
    lag7_mean = np.full_like(rel_mat, np.nan)
    lag7_std = np.full_like(rel_mat, np.nan)
    for t in range(7, t_total):
        w = rel_mat[:, t - 7 : t]
        lag7_mean[:, t] = w.mean(axis=1)
        lag7_std[:, t] = w.std(axis=1)

    df["rel_sale"] = rel_mat.ravel()
    df["log_sale"] = np.log1p(df["sale_amount"].to_numpy(dtype=np.float32))
    df["lag1_rel"] = lag1_mat.ravel()
    df["lag7_mean_rel"] = lag7_mean.ravel()
    df["lag7_std_rel"] = lag7_std.ravel()

    # =========================================================================
    # PILLAR 1: VARIANCE DECOMPOSITION (ICC) & CROSS-SECTIONAL RESIDUAL CORR
    # =========================================================================
    print("\n" + "=" * 76)
    print("PILLAR 1. CROSS-SECTIONAL DEPENDENCE (VARIANCE DECOMPOSITION & CORRELATION)")
    print("=" * 76)
    ns_df = df[df["stock_hour6_22_cnt"] == 0]
    print("One-way Variance Explained (R^2) on non-stockout rows:")
    print(f"  {'Group':20s} | {'raw log1p(sale)':>16s} | {'rel_sale (norm)':>16s}")
    print("  " + "-" * 58)
    for col in ["city_id", "store_id", "first_category_id", "product_id", "day_idx"]:
        r2_raw = variance_explained(ns_df, "log_sale", col)
        r2_rel = variance_explained(ns_df, "rel_sale", col)
        print(f"  {col:20s} | {r2_raw * 100:15.2f}% | {r2_rel * 100:15.2f}%")

    # Residualize rel_sale by removing calendar + promo/discount effects
    meta = df.iloc[::t_total][["city_id", "store_id", "first_category_id", "product_id"]].reset_index(drop=True)
    # Build residual matrix (NaN on stockout days)
    X_cal = df[["discount", "holiday_flag", "activity_flag", "is_weekend"]].to_numpy(dtype=np.float32)
    mask_ns_flat = (df["stock_hour6_22_cnt"] == 0).to_numpy()
    beta_cal = ols_slopes(X_cal[mask_ns_flat], df["rel_sale"].to_numpy(dtype=np.float32)[mask_ns_flat])
    pred_cal = beta_cal[0] + X_cal @ beta_cal[1:]
    resid_flat = np.where(mask_ns_flat, df["rel_sale"].to_numpy(dtype=np.float32) - pred_cal, np.nan)
    resid_mat = resid_flat.reshape(n_series, t_total)

    # Sample 3,000 pairs for each relationship type
    by_store = meta.groupby("store_id").indices
    by_prod_city = meta.groupby(["product_id", "city_id"]).indices
    by_prod = meta.groupby("product_id").indices

    def sample_within(groups: dict, n_pairs: int = 3000) -> list[tuple[int, int]]:
        valid_keys = [k for k, idxs in groups.items() if len(idxs) >= 2]
        out = []
        for _ in range(n_pairs):
            k = valid_keys[int(RNG_PAIRS.integers(len(valid_keys)))]
            i, j = RNG_PAIRS.choice(groups[k], 2, replace=False)
            out.append((int(i), int(j)))
        return out

    # Same product, different city
    same_prod_diff_city = []
    prod_keys = [k for k, idxs in by_prod.items() if len(idxs) >= 2]
    cities_arr = meta["city_id"].to_numpy()
    prods_arr = meta["product_id"].to_numpy()
    stores_arr = meta["store_id"].to_numpy()
    for _ in range(6000):
        k = prod_keys[int(RNG_PAIRS.integers(len(prod_keys)))]
        i, j = RNG_PAIRS.choice(by_prod[k], 2, replace=False)
        if cities_arr[i] != cities_arr[j]:
            same_prod_diff_city.append((int(i), int(j)))
            if len(same_prod_diff_city) >= 3000:
                break

    # Completely unrelated pairs (diff store, diff city, diff product)
    diff_all = []
    while len(diff_all) < 3000:
        i = int(RNG_PAIRS.integers(n_series))
        j = int(RNG_PAIRS.integers(n_series))
        if stores_arr[i] != stores_arr[j] and cities_arr[i] != cities_arr[j] and prods_arr[i] != prods_arr[j]:
            diff_all.append((i, j))

    print("\nPairwise Residual Correlation across time (after removing calendar/promo/discount):")
    for label, pairs in [
        ("Same Store, Diff Product", sample_within(by_store)),
        ("Same Product, Same City, Diff Store", sample_within(by_prod_city)),
        ("Same Product, Diff City, Diff Store", same_prod_diff_city),
        ("Diff Store, Diff City, Diff Product", diff_all),
    ]:
        mean_r, med_r, cnt = pairwise_corr_sample(resid_mat, pairs)
        print(f"  {label:38s}: mean r = {mean_r:+.4f}, median r = {med_r:+.4f} (n={cnt})")

    # =========================================================================
    # PILLAR 2: TEMPORAL DRIFT ACROSS 97 DAYS (SPRING -> EARLY SUMMER)
    # =========================================================================
    print("\n" + "=" * 76)
    print("PILLAR 2. TEMPORAL DRIFT ACROSS 97 DAYS (P1: d7-55 | P2: d56-76 | P3: d77-96)")
    print("=" * 76)
    df_valid = df[(df["stock_hour6_22_cnt"] == 0) & (df["day_idx"] >= 7)].copy()
    bins_t = [6, 55, 76, 97]
    labels_t = ["P1 (Mar28-May22)", "P2 (May23-Jun12)", "P3 (Jun13-Jul02)"]
    df_valid["period"] = pd.cut(df_valid["day_idx"], bins=bins_t, labels=labels_t)

    slope_feats = ["lag7_mean_rel", "discount", "holiday_flag", "activity_flag", "is_weekend"]
    print(f"  {'Period':18s} | {'rows':>9s} | {'mean_rel':>8s} | {'disc<1':>6s} | {'temp':>5s} | {'b_lag7':>7s} {'b_disc':>7s} {'b_hol':>7s} {'b_act':>7s} {'b_wknd':>7s}")
    print("  " + "-" * 102)
    for p_label in labels_t:
        sub = df_valid[df_valid["period"] == p_label]
        b = ols_slopes(sub[slope_feats].to_numpy(dtype=np.float32), sub["rel_sale"].to_numpy(dtype=np.float32))[1:]
        print(
            f"  {p_label:18s} | {len(sub):9,d} | {sub['rel_sale'].mean():8.3f} | "
            f"{(sub['discount'] < 0.999).mean()*100:5.1f}% | {sub['avg_temperature'].mean():5.1f} | "
            f"{b[0]:+7.3f} {b[1]:+7.3f} {b[2]:+7.3f} {b[3]:+7.3f} {b[4]:+7.3f}"
        )
        # lstsq silently splits the effect of perfectly collinear columns; flag those slopes.
        corr = np.corrcoef(sub[slope_feats].to_numpy(dtype=np.float64), rowvar=False)
        for i in range(len(slope_feats)):
            for j in range(i + 1, len(slope_feats)):
                if abs(corr[i, j]) > COLLINEAR_CORR:
                    print(f"    ! {slope_feats[i]} ~ {slope_feats[j]} corr={corr[i, j]:+.3f}: these two slopes are not identifiable")

    # =========================================================================
    # PILLAR 3: CANDIDATE SPLIT STRATEGY COMPARISON
    # =========================================================================
    print("\n" + "=" * 76)
    print("PILLAR 3. CANDIDATE SPLIT DIAGNOSTICS (Adv AUC / PSI / P(Y|X) Slope / Residual Drift)")
    print("=" * 76)
    feat_cols = ["lag1_rel", "lag7_mean_rel", "lag7_std_rel", "dow", "holiday_flag", "discount", "activity_flag"]

    # Helper: split unique IDs 70/15/15
    stores = np.sort(df_valid["store_id"].unique())
    stores_shuf = RNG_SPLITS.permutation(stores)
    n_st = len(stores_shuf)
    st_tr = set(stores_shuf[: int(0.70 * n_st)])
    st_va = set(stores_shuf[int(0.70 * n_st) : int(0.85 * n_st)])
    st_ev = set(stores_shuf[int(0.85 * n_st) :])

    # Stratified Unseen Store: the CANONICAL split actually used downstream (verified, not re-derived)
    store_meta = meta[["store_id", "city_id"]].drop_duplicates().sort_values("store_id")
    sst_tr, sst_va, sst_ev = load_canonical_store_splits(store_meta)

    # Unseen City split (sorted by store count, round-robin stratified so sizes balance)
    city_counts = meta.groupby("city_id")["store_id"].nunique().sort_values(ascending=False).index.to_numpy()
    # Assign 12 cities train, 3 val, 3 eval balanced by size
    c_tr, c_va, c_ev = set(), set(), set()
    for idx, cid in enumerate(city_counts):
        rem = idx % 6
        if rem == 4:
            c_va.add(cid)
        elif rem == 5:
            c_ev.add(cid)
        else:
            c_tr.add(cid)

    # Stratified Unseen Product by first_category_id
    p_cat = meta.groupby("product_id")["first_category_id"].first()
    p_tr, p_va, p_ev = set(), set(), set()
    for cat_id, grp in p_cat.groupby(p_cat):
        p_ids = RNG_SPLITS.permutation(grp.index.to_numpy())
        k1 = max(1, int(0.70 * len(p_ids)))
        k2 = max(k1 + 1, int(0.85 * len(p_ids))) if len(p_ids) >= 3 else len(p_ids)
        p_tr.update(p_ids[:k1])
        p_va.update(p_ids[k1:k2])
        p_ev.update(p_ids[k2:])

    s_col = df_valid["store_id"]
    c_col = df_valid["city_id"]
    p_col = df_valid["product_id"]
    d_col = df_valid["day_idx"]

    splits = [
        ("1. Random Unseen Store", s_col.isin(st_tr).to_numpy(), s_col.isin(st_va).to_numpy(), s_col.isin(st_ev).to_numpy()),
        ("2. Stratified Unseen Store [canon]", s_col.isin(sst_tr).to_numpy(), s_col.isin(sst_va).to_numpy(), s_col.isin(sst_ev).to_numpy()),
        ("3. Unseen City (Strict Geo)", c_col.isin(c_tr).to_numpy(), c_col.isin(c_va).to_numpy(), c_col.isin(c_ev).to_numpy()),
        ("4. Stratified Unseen Product", p_col.isin(p_tr).to_numpy(), p_col.isin(p_va).to_numpy(), p_col.isin(p_ev).to_numpy()),
        ("5. Temporal (P1 / P2 / P3)", (d_col <= 55).to_numpy(), ((d_col > 55) & (d_col <= 76)).to_numpy(), (d_col > 76).to_numpy()),
        (
            "6. Spatio-Temporal (Store x Time)",
            (s_col.isin(sst_tr) & (d_col <= 55)).to_numpy(),
            (s_col.isin(sst_va) & (d_col > 55) & (d_col <= 76)).to_numpy(),
            (s_col.isin(sst_ev) & (d_col > 76)).to_numpy(),
        ),
    ]

    results = []
    for name, m_tr, m_va, m_ev in splits:
        res = evaluate_split(name, df_valid, m_tr, m_va, m_ev, feat_cols)
        results.append(res)

    print(
        f"  {'Split Strategy':34s} | {'AdvAUC':>6s} | {'MaxPSI':>6s} ({'feat':>12s}) | "
        f"{'MaxΔβ':>6s} ({'feat':>12s}) | {'MAE_tr':>6s} {'MAE_va':>6s} {'MAE_ev':>6s} ({'Gap':>6s}) | {'Bias':>7s}"
    )
    print("  " + "-" * 132)
    for r in results:
        print(
            f"  {r['split']:34s} | {r['adv_auc']:6.4f} | {r['max_psi']:6.4f} ({r['top_psi_feat']:>12s}) | "
            f"{r['max_slope_diff']:6.4f} ({r['max_slope_feat']:>12s}) | "
            f"{r['mae_tr_cv']:6.4f} {r['mae_va']:6.4f} {r['mae_ev']:6.4f} ({r['mae_gap_pct']:+5.1f}%) | {r['bias_ev']:+7.4f}"
        )

    # =========================================================================
    # PILLAR 3b: IS THE CANONICAL SPLIT UNUSUAL? (null = other city-stratified store splits)
    # =========================================================================
    print("\n" + "=" * 76)
    print(f"PILLAR 3b. CANONICAL STRATIFIED STORE SPLIT vs NULL OF {N_NULL_SPLITS} ALTERNATIVE SEEDS")
    print("=" * 76)
    null_results = []
    for k in range(N_NULL_SPLITS):
        alt = assign_stratified_store_splits(store_meta, seed=SEED + NULL_SEED_OFFSET + k)
        a_tr, a_va, a_ev = split_sets(alt)
        null_results.append(
            evaluate_split(f"null-{k}", df_valid, s_col.isin(a_tr).to_numpy(), s_col.isin(a_va).to_numpy(), s_col.isin(a_ev).to_numpy(), feat_cols)
        )
    canon_res = results[1]
    for metric in ["adv_auc", "max_psi", "max_slope_diff", "mae_gap_pct", "bias_ev"]:
        null_vals = np.array([r[metric] for r in null_results], dtype=np.float64)
        print(f"  {metric:16s} | canon {canon_res[metric]:+9.4f} | {summarize_against_null(canon_res[metric], null_vals)}")


if __name__ == "__main__":
    main()
