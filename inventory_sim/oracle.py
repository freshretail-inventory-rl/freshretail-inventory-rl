"""Exact MILP Hindsight Oracle (clamped offline lower bound) using scipy.optimize.milp."""

from __future__ import annotations

from collections import defaultdict
from math import floor

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from .config import EnvConfig
from .env import InventoryEnv, Scenario


def _extract_episode_realizations(env: InventoryEnv, key, case_seed: int) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay warmup via env.reset and extract exact scored-day demand realizations."""
    env.reset(seed=case_seed, options={"scenario_id": key})
    cfg = env.config
    scenario = env._scenario
    assert scenario is not None
    init_cohorts = env._cohorts.copy()
    init_arrival = int(env._next_arrival)

    T = cfg.episode_days
    d0 = np.zeros(T, dtype=np.int64)
    d1 = np.zeros(T, dtype=np.int64)
    l0 = np.zeros(T, dtype=np.int64)
    l1 = np.zeros(T, dtype=np.int64)

    for t in range(T):
        day = cfg.warmup_days + t
        base_demand = int(scenario.demand[day])
        org = int(env._demand_model.sample_demand(day, base_demand, 0, scenario.category, cfg))
        d0[t] = org
        l0[t] = int(floor(org * cfg.lifo_share + 0.5)) if cfg.shelf_life is not None else 0
        if cfg.promo_enabled:
            raw_p = int(env._demand_model.sample_demand(day, base_demand, 1, scenario.category, cfg))
            cal_row = scenario.calendar[day]
            already_promo = (float(cal_row[3]) == 1.0) or (float(cal_row[2]) < 0.92)
            if day >= cfg.warmup_days and cfg.historical_promo_attenuation < 1.0 and already_promo:
                inc = max(0, int(floor(cfg.historical_promo_attenuation * (raw_p - org) + 0.5)))
                prm = org + inc
            else:
                prm = raw_p
            d1[t] = prm
            l1[t] = int(floor(prm * cfg.promo_lifo_share + 0.5)) if cfg.shelf_life is not None else 0
        else:
            d1[t] = org
            l1[t] = l0[t]

    return init_cohorts, init_arrival, d0, d1, l0, l1


class _ConstraintBuilder:
    def __init__(self, n_vars: int) -> None:
        self.n_vars = n_vars
        self._rows: list[int] = []
        self._cols: list[int] = []
        self._vals: list[float] = []
        self._lb: list[float] = []
        self._ub: list[float] = []

    def add(self, terms: dict[int, float] | list[tuple[int, float]], lb: float, ub: float) -> None:
        row_idx = len(self._lb)
        items = terms.items() if isinstance(terms, dict) else terms
        for col, val in items:
            if val != 0.0:
                self._rows.append(row_idx)
                self._cols.append(int(col))
                self._vals.append(float(val))
        self._lb.append(float(lb))
        self._ub.append(float(ub))

    def build(self) -> LinearConstraint:
        mat = sparse.csc_matrix(
            (self._vals, (self._rows, self._cols)),
            shape=(len(self._lb), self.n_vars),
            dtype=np.float64,
        )
        return LinearConstraint(mat, np.asarray(self._lb, dtype=np.float64), np.asarray(self._ub, dtype=np.float64))


def solve_episode_oracle(env: InventoryEnv, key, case_seed: int) -> dict:
    """Solve exact hindsight MILP for one scenario and verify cost ledger via env replay."""
    cfg = env.config
    T = cfg.episode_days
    LT = cfg.lead_time
    init_cohorts, init_arrival, d0, d1, l0, l1 = _extract_episode_realizations(env, key, case_seed)

    max_stock = max(int(init_cohorts.sum()), cfg.capacity or 0) + cfg.max_order * T + int(d1.max()) + 10
    M = float(max_stock)

    # Variable index allocator
    names_count = 0

    def alloc(shape: tuple[int, ...] = ()) -> np.ndarray | int:
        nonlocal names_count
        if not shape:
            idx = names_count
            names_count += 1
            return idx
        size = int(np.prod(shape))
        arr = np.arange(names_count, names_count + size, dtype=np.int64).reshape(shape)
        names_count += size
        return arr

    # Decision variables
    order = alloc((T,))
    is_ord = alloc((T,)) if cfg.fixed_order_cost > 0.0 else None
    promo = alloc((T,)) if cfg.promo_enabled else None

    if cfg.shelf_life is None:
        # Non-perishable formulation (v0 and noise/batch ablations)
        inv = alloc((T,))
        sold = alloc((T,))
        ending = alloc((T,))
        lost = alloc((T,))
        overflow = alloc((T,))
        z_out = alloc((T,))
        promo_var = alloc((T,)) if cfg.promo_enabled else None
        n_vars = names_count

        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.full(n_vars, M, dtype=np.float64)
        integrality = np.zeros(n_vars, dtype=np.int64)
        c = np.zeros(n_vars, dtype=np.float64)
        cb = _ConstraintBuilder(n_vars)

        for t in range(T):
            o_idx = int(order[t])
            ub[o_idx] = cfg.max_order if t < T - LT else 0.0
            integrality[o_idx] = 1
            if is_ord is not None:
                io_idx = int(is_ord[t])
                ub[io_idx] = 1.0 if t < T - LT else 0.0
                integrality[io_idx] = 1
                c[io_idx] = cfg.fixed_order_cost
                cb.add({o_idx: 1.0, io_idx: -float(cfg.max_order)}, -np.inf, 0.0)
            if promo is not None:
                p_idx = int(promo[t])
                ub[p_idx] = 1.0
                integrality[p_idx] = 1
                c[p_idx] = cfg.promo_fixed_cost

            integrality[int(lost[t])] = 1
            integrality[int(z_out[t])] = 1
            ub[int(z_out[t])] = 1.0
            if cfg.capacity is None:
                ub[int(overflow[t])] = 0.0

            c[int(ending[t])] = cfg.holding_cost
            c[int(lost[t])] = cfg.shortage_cost
            c[int(overflow[t])] = cfg.overflow_cost
            if promo_var is not None:
                c[int(promo_var[t])] = cfg.promo_unit_cost

            # Initial inventory and transition (order placed on day t arrives at end of day t+1 -> stock[t+2])
            if t == 0:
                cb.add({int(inv[0]): 1.0}, float(init_cohorts[0]), float(init_cohorts[0]))
            elif t == 1:
                cb.add(
                    {int(inv[1]): 1.0, int(ending[0]): -1.0, int(overflow[0]): 1.0},
                    float(init_arrival),
                    float(init_arrival),
                )
            else:
                cb.add(
                    {int(inv[t]): 1.0, int(ending[t - 1]): -1.0, int(order[t - 2]): -1.0, int(overflow[t - 1]): 1.0},
                    0.0,
                    0.0,
                )

            # Balance: sold + ending == inv
            cb.add({int(sold[t]): 1.0, int(ending[t]): 1.0, int(inv[t]): -1.0}, 0.0, 0.0)

            # Demand cap and forced full-sale min(inv, demand)
            if promo is not None:
                p_idx = int(promo[t])
                dd = float(d1[t] - d0[t])
                # sold <= d0 + dd * p
                cb.add({int(sold[t]): 1.0, p_idx: -dd}, -np.inf, float(d0[t]))
                # d0 + dd * p - sold <= M * z_out
                cb.add({int(sold[t]): -1.0, p_idx: dd, int(z_out[t]): -M}, -np.inf, -float(d0[t]))
            else:
                cb.add({int(sold[t]): 1.0}, -np.inf, float(d0[t]))
                cb.add({int(sold[t]): -1.0, int(z_out[t]): -M}, -np.inf, -float(d0[t]))
            # ending <= M * (1 - z_out) -> ending + M * z_out <= M
            cb.add({int(ending[t]): 1.0, int(z_out[t]): M}, -np.inf, M)

            # Capacity on t + 1 (or terminal roll on t = T - 1)
            if cfg.capacity is not None:
                cap = float(cfg.capacity)
                if t < T - 1:
                    cb.add({int(inv[t + 1]): 1.0}, -np.inf, cap)
                else:
                    if T == 1:
                        cb.add(
                            {int(ending[t]): 1.0, int(overflow[t]): -1.0},
                            -np.inf,
                            cap - float(init_arrival),
                        )
                    else:
                        cb.add(
                            {int(ending[t]): 1.0, int(order[t - 1]): 1.0, int(overflow[t]): -1.0},
                            -np.inf,
                            cap,
                        )

            # Lost sales
            cb.add({int(lost[t]): 1.0, int(sold[t]): 1.0}, float(d0[t]), np.inf)
            if promo is not None and d1[t] > 0:
                p_idx = int(promo[t])
                ratio = float(d0[t]) / float(d1[t])
                # lost >= d0 - ratio * sold - 0.5 - M*(1 - p) -> lost + ratio*sold - M*p >= d0 - 0.5 - M
                cb.add({int(lost[t]): 1.0, int(sold[t]): ratio, p_idx: -M}, float(d0[t]) - 0.5 - M, np.inf)

            if promo_var is not None and promo is not None:
                # promo_var >= sold - M*(1 - p) -> promo_var - sold - M*p >= -M
                cb.add({int(promo_var[t]): 1.0, int(sold[t]): -1.0, int(promo[t]): -M}, -M, np.inf)
    else:
        L = int(cfg.shelf_life)
        stock = alloc((T, L))
        take_l = alloc((T, L))
        take_f = alloc((T, L))
        r1 = alloc((T, L))
        r2 = alloc((T, L))
        unmet_l = alloc((T,))
        unmet_f = alloc((T,))
        z_l = alloc((T, L))
        z_f = alloc((T, L))
        spoiled = alloc((T,))
        ending = alloc((T,))
        lost = alloc((T,))
        ov = alloc((T, L))
        promo_var = alloc((T,)) if cfg.promo_enabled else None
        n_vars = names_count

        lb = np.zeros(n_vars, dtype=np.float64)
        ub = np.full(n_vars, M, dtype=np.float64)
        integrality = np.zeros(n_vars, dtype=np.int64)
        c = np.zeros(n_vars, dtype=np.float64)
        cb = _ConstraintBuilder(n_vars)

        for t in range(T):
            o_idx = int(order[t])
            ub[o_idx] = cfg.max_order if t < T - LT else 0.0
            integrality[o_idx] = 1
            if is_ord is not None:
                io_idx = int(is_ord[t])
                ub[io_idx] = 1.0 if t < T - LT else 0.0
                integrality[io_idx] = 1
                c[io_idx] = cfg.fixed_order_cost
                cb.add({o_idx: 1.0, io_idx: -float(cfg.max_order)}, -np.inf, 0.0)
            if promo is not None:
                p_idx = int(promo[t])
                ub[p_idx] = 1.0
                integrality[p_idx] = 1
                c[p_idx] = cfg.promo_fixed_cost

            integrality[int(lost[t])] = 1
            c[int(ending[t])] = cfg.holding_cost
            c[int(lost[t])] = cfg.shortage_cost
            c[int(spoiled[t])] = cfg.spoilage_cost
            for k in range(L):
                c[int(ov[t, k])] = cfg.overflow_cost
                if cfg.capacity is None:
                    ub[int(ov[t, k])] = 0.0
                integrality[int(z_l[t, k])] = 1
                ub[int(z_l[t, k])] = 1.0
                integrality[int(z_f[t, k])] = 1
                ub[int(z_f[t, k])] = 1.0
                integrality[int(take_l[t, k])] = 1
                integrality[int(take_f[t, k])] = 1

            if promo_var is not None:
                c[int(promo_var[t])] = cfg.promo_unit_cost

            # Initial stock[0, k] or roll from t - 1
            if t == 0:
                for k in range(L):
                    cb.add({int(stock[0, k]): 1.0}, float(init_cohorts[k]), float(init_cohorts[k]))
            else:
                # stock[t, 0] == arr[t-1] - ov[t-1, 0]
                arr_prev = order[t - 1]
                if t == 1:
                    cb.add({int(stock[1, 0]): 1.0, int(ov[0, 0]): 1.0}, float(init_arrival), float(init_arrival))
                else:
                    cb.add({int(stock[t, 0]): 1.0, int(ov[t - 1, 0]): 1.0, int(order[t - 2]): -1.0}, 0.0, 0.0)
                for k in range(1, L):
                    cb.add({int(stock[t, k]): 1.0, int(ov[t - 1, k]): 1.0, int(r2[t - 1, k - 1]): -1.0}, 0.0, 0.0)
                if cfg.capacity is not None:
                    cb.add({int(stock[t, k]): 1.0 for k in range(L)}, -np.inf, float(cfg.capacity))

            if t == T - 1 and cfg.capacity is not None:
                # Terminal roll overflow on day T-1
                terms = {int(r2[t, k - 1]): 1.0 for k in range(1, L)}
                for k in range(L):
                    terms[int(ov[t, k])] = -1.0
                if T == 1:
                    cb.add(terms, -np.inf, float(cfg.capacity) - float(init_arrival))
                else:
                    terms[int(order[t - 1])] = 1.0
                    cb.add(terms, -np.inf, float(cfg.capacity))

            # LIFO and FIFO accounting
            for k in range(L):
                cb.add({int(stock[t, k]): 1.0, int(take_l[t, k]): -1.0, int(r1[t, k]): -1.0}, 0.0, 0.0)
                cb.add({int(r1[t, k]): 1.0, int(take_f[t, k]): -1.0, int(r2[t, k]): -1.0}, 0.0, 0.0)

            # sum take_l + unmet_l == l0 + (l1 - l0)*p
            tl_terms = {int(take_l[t, k]): 1.0 for k in range(L)}
            tl_terms[int(unmet_l[t])] = 1.0
            if promo is not None:
                tl_terms[int(promo[t])] = -float(l1[t] - l0[t])
            cb.add(tl_terms, float(l0[t]), float(l0[t]))

            # sum take_l + sum take_f + unmet_f == d0 + (d1 - d0)*p
            tf_terms = {int(take_l[t, k]): 1.0 for k in range(L)}
            for k in range(L):
                tf_terms[int(take_f[t, k])] = 1.0
            tf_terms[int(unmet_f[t])] = 1.0
            if promo is not None:
                tf_terms[int(promo[t])] = -float(d1[t] - d0[t])
            cb.add(tf_terms, float(d0[t]), float(d0[t]))

            # Ordering constraints for LIFO (0 -> L-1) and FIFO (L-1 -> 0)
            for k in range(L):
                # r1[t, k] <= M * (1 - z_l[t, k])
                cb.add({int(r1[t, k]): 1.0, int(z_l[t, k]): M}, -np.inf, M)
                # sum_{j>k} take_l[t, j] + unmet_l[t] <= M * z_l[t, k]
                after_terms = {int(take_l[t, j]): 1.0 for j in range(k + 1, L)}
                after_terms[int(unmet_l[t])] = 1.0
                after_terms[int(z_l[t, k])] = -M
                cb.add(after_terms, -np.inf, 0.0)

                # r2[t, k] <= M * (1 - z_f[t, k])
                cb.add({int(r2[t, k]): 1.0, int(z_f[t, k]): M}, -np.inf, M)
                # sum_{j<k} take_f[t, j] + unmet_f[t] <= M * z_f[t, k]
                before_terms = {int(take_f[t, j]): 1.0 for j in range(0, k)}
                before_terms[int(unmet_f[t])] = 1.0
                before_terms[int(z_f[t, k])] = -M
                cb.add(before_terms, -np.inf, 0.0)

            # Spoilage and ending inventory
            cb.add({int(spoiled[t]): 1.0, int(r2[t, L - 1]): -1.0}, 0.0, 0.0)
            end_terms = {int(r2[t, k]): 1.0 for k in range(L - 1)}
            end_terms[int(ending[t])] = -1.0
            cb.add(end_terms, 0.0, 0.0)

            # Lost sales
            sold_terms = {int(take_l[t, k]): 1.0 for k in range(L)}
            for k in range(L):
                sold_terms[int(take_f[t, k])] = 1.0
            cb.add({**sold_terms, int(lost[t]): 1.0}, float(d0[t]), np.inf)
            if promo is not None and d1[t] > 0:
                ratio = float(d0[t]) / float(d1[t])
                scaled_terms = {col: coef * ratio for col, coef in sold_terms.items()}
                scaled_terms[int(lost[t])] = 1.0
                scaled_terms[int(promo[t])] = -M
                cb.add(scaled_terms, float(d0[t]) - 0.5 - M, np.inf)

            # Cohort-weighted promo unit cost when p == 1
            if promo_var is not None and promo is not None:
                pv_terms: dict[int, float] = {int(promo_var[t]): 1.0, int(promo[t]): -M}
                sf = float(cfg.promo_fresh_cost_share)
                pv_terms[int(take_l[t, 0])] = -sf
                pv_terms[int(take_f[t, 0])] = -sf
                for k in range(1, L):
                    pv_terms[int(take_l[t, k])] = -1.0
                    pv_terms[int(take_f[t, k])] = -1.0
                cb.add(pv_terms, -M, np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=cb.build(),
        options={"presolve": True, "mip_rel_gap": 1e-6},
    )
    if not res.success:
        raise RuntimeError(f"MILP hindsight oracle failed for key={key}: {res.message}")

    x = res.x
    orders = [int(round(float(x[int(order[t])]))) for t in range(T)]
    promos = [int(round(float(x[int(promo[t])]))) if promo is not None else 0 for t in range(T)]

    # Exact replay through InventoryEnv to verify objective equivalence and obtain full diagnostics.
    obs, _ = env.reset(seed=case_seed, options={"scenario_id": key})
    del obs
    ledger_totals = np.zeros(11, dtype=np.float64)
    day_records: list[dict[str, float]] = []
    for t in range(T):
        cohorts = env._cohorts.copy()
        has_expiring = len(cohorts) >= 2 and int(cohorts[-1]) > 0
        _, _, _, _, info = env.step(cfg.encode_action(orders[t], promos[t]))
        ledger_totals += (
            float(info["total_cost"]),
            float(info["holding_cost"]),
            float(info["shortage_cost"]),
            float(info.get("spoilage_cost", 0.0)),
            float(info.get("order_cost", 0.0)),
            float(info.get("promo_cost", 0.0)),
            float(info.get("overflow_cost", 0.0)),
            float(info["sold"]),
            float(info["lost_sales"]),
            float(info["ending_inventory"]),
            float(info.get("spoiled", 0)),
        )
        day_records.append({
            "day": float(t + 1),
            "order": float(orders[t]),
            "promo_flag": float(promos[t]),
            "has_expiring": 1.0 if has_expiring else 0.0,
            "spoiled": float(info.get("spoiled", 0)),
            "ending_inventory": float(info["ending_inventory"]),
            "lost_sales": float(info["lost_sales"]),
            "total_cost": float(info["total_cost"]),
        })

    replayed_cost = float(ledger_totals[0])
    # MILP uses exact integer constraints so replayed cost must match or upper-bound res.fun.
    if float(res.fun) > replayed_cost + 1e-3:
        raise RuntimeError(f"Oracle lower bound violation for key={key}: milp={res.fun:.4f} > replay={replayed_cost:.4f}")

    return {
        "total_cost": replayed_cost,
        "milp_lower_bound": float(res.fun),
        "holding_cost": float(ledger_totals[1]),
        "shortage_cost": float(ledger_totals[2]),
        "spoilage_cost": float(ledger_totals[3]),
        "order_cost": float(ledger_totals[4]),
        "promo_cost": float(ledger_totals[5]),
        "overflow_cost": float(ledger_totals[6]),
        "sold": float(ledger_totals[7]),
        "lost_sales": float(ledger_totals[8]),
        "ending_inventory": float(ledger_totals[9]),
        "spoiled_units": float(ledger_totals[10]),
        "order_days": float(sum(1 for o in orders if o > 0)),
        "promo_days": float(sum(promos)),
        "max_orders": int(sum(1 for o in orders if o == cfg.max_order)),
        "day_records": day_records,
    }


def evaluate_hindsight_oracle(
    env: InventoryEnv,
    scenario_ids,
    *,
    eval_seed: int = 0,
    return_case_costs: bool = False,
    return_daily_profile: bool = False,
) -> dict:
    """Evaluate exact MILP Hindsight Oracle across scenario_ids with paired CRN seeds."""
    keys = list(scenario_ids)
    if not keys:
        raise ValueError("no scenarios to evaluate")

    cfg = env.config
    T = cfg.episode_days
    totals = np.zeros(15, dtype=np.float64)
    store_costs: dict[int, list] = defaultdict(lambda: [0.0, 0])
    case_costs: list[float] = []
    milp_gaps: list[float] = []  # replayed cost minus MILP objective, per scenario
    day_acc = np.zeros((T, 11), dtype=np.float64)

    for idx, key in enumerate(keys):
        case_seed = int(
            np.random.SeedSequence([eval_seed, idx, *(int(x) for x in key)]).generate_state(1)[0]
        )
        ep = solve_episode_oracle(env, key, case_seed)
        ep_cost = ep["total_cost"]
        case_costs.append(ep_cost)
        milp_gaps.append(ep_cost - ep["milp_lower_bound"])
        totals += (
            ep_cost,
            ep["holding_cost"],
            ep["shortage_cost"],
            ep["spoilage_cost"],
            ep["order_cost"],
            ep["promo_cost"],
            ep["overflow_cost"],
            ep["sold"],
            ep["lost_sales"],
            ep["ending_inventory"],
            ep["spoiled_units"],
            float(T),
            float(ep["max_orders"]),
            ep["order_days"],
            ep["promo_days"],
        )
        st = store_costs[key[0]]
        st[0] += ep_cost
        st[1] += 1
        for d_idx, rec in enumerate(ep["day_records"]):
            row = day_acc[d_idx]
            row[0] += rec["order"]
            row[1] += 1.0 if rec["order"] > 0 else 0.0
            row[2] += rec["promo_flag"]
            if rec["has_expiring"] > 0.5:
                row[3] += 1.0
                row[4] += rec["promo_flag"]
            else:
                row[5] += 1.0
                row[6] += rec["promo_flag"]
            row[7] += rec["spoiled"]
            row[8] += rec["ending_inventory"]
            row[9] += rec["lost_sales"]
            row[10] += rec["total_cost"]

    n = len(keys)
    (
        total_cost,
        holding,
        shortage,
        spoilage,
        order_cost,
        promo_cost,
        overflow_cost,
        sold,
        lost,
        inventory,
        spoiled_units,
        days,
        max_orders,
        order_days,
        promo_days,
    ) = totals

    out: dict = {
        "episodes": n,
        "stores": len(store_costs),
        "mean_cost": float(total_cost / n),
        "mean_holding_cost": float(holding / n),
        "mean_shortage_cost": float(shortage / n),
        "mean_spoilage_cost": float(spoilage / n),
        "mean_order_cost": float(order_cost / n),
        "mean_promo_cost": float(promo_cost / n),
        "mean_overflow_cost": float(overflow_cost / n),
        "mean_ending_inventory": float(inventory / days),
        "mean_spoiled_units": float(spoiled_units / n),
        "fill_rate": float(sold / (sold + lost)) if (sold + lost) > 0 else None,
        "store_macro_mean_cost": float(
            np.mean([sc / cnt for sc, cnt in store_costs.values()])
        ),
        "max_orders": int(max_orders),
        "order_rate": float(order_days / days),
        "promo_rate": float(promo_days / days),
        "max_milp_gap": float(max(milp_gaps)),
        "mean_milp_gap": float(np.mean(milp_gaps)),
    }
    if return_case_costs:
        out["case_costs"] = case_costs
    if return_daily_profile:
        daily: list[dict[str, float]] = []
        for d in range(T):
            r = day_acc[d]
            daily.append({
                "day": d + 1,
                "mean_order": float(r[0] / n),
                "order_rate": float(r[1] / n),
                "promo_rate": float(r[2] / n),
                "promo_rate_expiring": float(r[4] / r[3]) if r[3] > 0 else 0.0,
                "promo_rate_no_expiring": float(r[6] / r[5]) if r[5] > 0 else 0.0,
                "expiring_fraction": float(r[3] / n),
                "mean_spoiled": float(r[7] / n),
                "mean_ending_inventory": float(r[8] / n),
                "mean_lost_sales": float(r[9] / n),
                "mean_total_cost": float(r[10] / n),
            })
        out["daily_profile"] = daily
    return out
