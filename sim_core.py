"""
DBA Simulation — Stage 1: core inventory replenishment engine (vectorized).

Study: AI-Enabled Digital Twin Systems for E-Commerce Supply Chain Replenishment.
This module simulates inventory replenishment decisions at a fulfillment node over a
365-day horizon, vectorized across many SKUs (Stock Keeping Units) with NumPy.

Factors (independent variables) implemented so far:
  - fidelity   : how accurately the digital twin reports the inventory position
                 (high fidelity = low observation noise on the ordering signal).
  - ai_config  : the decision-maker. Stage 1 supports 'baseline' (reactive) and
                 'rule'  (classical (s, S) policy). RL and Hybrid come in Stage 3.
  - volatility : demand coefficient of variation (CV).
  - disruption : probability and magnitude of supply lead-time extensions.

Outcomes (dependent variables):
  - cost_efficiency : total holding + ordering + shortage cost (lower = better).
  - service_level   : fill rate % (units fulfilled / units demanded).
  - stockout_events : count of SKU-days with a stockout (operational risk).
  - shortage_units  : total unmet demand (operational risk magnitude).

NOTE: This is a single-echelon (fulfillment-node) v1. Stage 2 validates it against the
Economic Order Quantity (EOQ) benchmark; multi-echelon and RL follow in later stages.
"""
import numpy as np

# Factor level -> parameter mappings (mid-points of the proposal's ranges)
LEVELS = {
    "volatility":      {"low": 0.40, "med": 0.75, "high": 1.25},          # demand CV
    "fidelity_latency": {"low": 3, "med": 1, "high": 0},                  # info staleness (days)
    "disruption":      {"low": (0.10, 0.075), "med": (0.20, 0.20), "high": (0.35, 0.40)},
    #                    (probability per order, extra fraction of lead time)
}

# ---- trained RL (Deep Q-Network) policy, loaded as NumPy for fast batched inference ----
_POLICY = None


def _load_policy():
    global _POLICY
    if _POLICY is None:
        import os
        d = np.load(os.path.join(os.path.dirname(__file__), "results", "dqn_policy.npz"))
        _POLICY = {"W1": d["net.0.weight"], "b1": d["net.0.bias"],
                   "W2": d["net.2.weight"], "b2": d["net.2.bias"],
                   "W3": d["net.4.weight"], "b3": d["net.4.bias"], "mult": d["mult"]}
    return _POLICY


def _rl_multiplier(states):
    P = _load_policy()
    h1 = np.maximum(states @ P["W1"].T + P["b1"], 0.0)
    h2 = np.maximum(h1 @ P["W2"].T + P["b2"], 0.0)
    Q = h2 @ P["W3"].T + P["b3"]
    return P["mult"][Q.argmax(1)]


def run_cell(fidelity="high", ai_config="rule", volatility="med", disruption="low",
             seed=0, n_sku=2000, T=365,
             price=50.0, holding_rate=0.25, ordering_cost=100.0, shortage_cost=50.0,
             base_L=7, z=1.65, deterministic=False, shock=None):
    """Run ONE simulation replication (one cell, one seed). Returns a metrics dict."""
    rng = np.random.default_rng(seed)
    cv = LEVELS["volatility"][volatility]
    lat = LEVELS["fidelity_latency"][fidelity]
    dis_p, dis_frac = LEVELS["disruption"][disruption]

    # --- per-SKU demand profile ---
    mu = rng.uniform(5, 40, n_sku)                       # mean daily demand per SKU
    if deterministic:                                    # pure EOQ-benchmark mode
        sigma = np.zeros(n_sku)
        demand = np.tile(mu, (T, 1))
        dis_p = 0.0                                      # no supply disruption for benchmark
    else:
        sigma = cv * mu
        shape = 1.0 / (cv ** 2)
        scale = mu * cv ** 2                             # gamma: mean=mu, CV=cv
        demand = rng.gamma(shape, scale, size=(T, n_sku))

    # --- classical (s, S) parameters ---
    SS = z * sigma * np.sqrt(base_L)                     # safety stock
    s = mu * base_L + SS                                 # reorder point
    annualD = mu * 365
    h_year = holding_rate * price                        # holding $/unit/year
    EOQ = np.sqrt(2 * ordering_cost * annualD / h_year)
    S = s + EOQ                                          # order-up-to level

    # --- state ---
    maxrow = T + base_L * 3 + 10
    pipeline = np.zeros((maxrow, n_sku))                 # scheduled arrivals [day, sku]
    on_hand = mu * base_L + SS
    in_transit = np.zeros(n_sku)
    idx = np.arange(n_sku)
    ip_hist = np.zeros((T, n_sku))                       # for fidelity latency
    recent7 = np.tile(mu, (7, 1))                        # rolling 7-day demand (RL state)
    dis_active = np.zeros(n_sku)                          # recent-disruption signal (RL state)

    tot_hold = tot_ord = tot_short_cost = 0.0
    tot_dem = tot_ful = tot_short_units = 0.0
    tot_ordered_units = tot_received_units = 0.0
    stockout_events = 0
    daily_fill = np.zeros(T)                             # daily fill rate (for robustness)

    for t in range(T):
        arr = pipeline[t]
        on_hand += arr
        in_transit -= arr
        tot_received_units += arr.sum()

        d = demand[t]
        if shock and shock["type"] == "demand" and shock["day"] <= t < shock["day"] + shock["window"]:
            d = d * shock["mag"]                          # H5: demand spike
        ful = np.minimum(on_hand, d)
        short = d - ful
        on_hand -= ful
        daily_fill[t] = ful.sum() / max(d.sum(), 1e-9)

        tot_dem += d.sum(); tot_ful += ful.sum()
        tot_short_units += short.sum()
        tot_short_cost += short.sum() * shortage_cost
        stockout_events += int((short > 1e-9).sum())
        tot_hold += on_hand.sum() * (h_year / 365.0)
        recent7 = np.roll(recent7, -1, axis=0); recent7[-1] = d

        # ordering decision on the (possibly stale) observed inventory position
        IP = on_hand + in_transit
        ip_hist[t] = IP
        IP_obs = ip_hist[max(t - lat, 0)]                      # fidelity = info latency
        if ai_config == "baseline":
            order_qty = np.where(on_hand <= 1e-9, np.maximum(S - IP_obs, 0.0), 0.0)
        elif ai_config == "rule":                      # classical (s, S)
            order_qty = np.where(IP_obs <= s, np.maximum(S - IP_obs, 0.0), 0.0)
        else:                                          # 'rl' or 'hybrid'
            states = np.stack([IP_obs / (mu * base_L), on_hand / (mu * base_L),
                               recent7.mean(0) / mu, np.full(n_sku, cv / 1.5),
                               dis_active], axis=1).astype(np.float32)
            z_rl = _rl_multiplier(states)              # adaptive safety-stock multiplier
            if ai_config == "hybrid":
                z_rl = np.maximum(z_rl, z)             # safety-stock floor (>= classical)
            s_dyn = mu * base_L + z_rl * sigma * np.sqrt(base_L)
            order_qty = np.where(IP_obs <= s_dyn, np.maximum(s_dyn + EOQ - IP_obs, 0.0), 0.0)

        tot_ord += int((order_qty > 1e-9).sum()) * ordering_cost
        tot_ordered_units += order_qty.sum()
        in_transit += order_qty

        # lead times, extended by disruptions
        Lt = np.full(n_sku, base_L)
        disr = rng.random(n_sku) < dis_p
        Lt = Lt + np.round(base_L * dis_frac * disr).astype(int)
        dis_active = np.where(disr, 1.0, np.maximum(dis_active - 0.2, 0.0))
        if shock and shock["type"] == "supply" and shock["day"] <= t < shock["day"] + shock["window"]:
            Lt = Lt + int(round(base_L * (shock["mag"] - 1)))    # H6: supply disruption
            arrive = np.minimum(t + Lt, maxrow - 1)
        arrive = np.minimum(t + Lt, maxrow - 1)
        np.add.at(pipeline, (arrive, idx), order_qty)

    return {
        "fidelity": fidelity, "ai_config": ai_config,
        "volatility": volatility, "disruption": disruption, "seed": seed,
        "cost_efficiency": tot_hold + tot_ord + tot_short_cost,
        "service_level": tot_ful / tot_dem * 100.0,
        "stockout_events": stockout_events,
        "shortage_units": tot_short_units,
        "holding": tot_hold, "ordering": tot_ord, "shortage_cost": tot_short_cost,
        "hold_plus_order": tot_hold + tot_ord,
        "ordered_units": tot_ordered_units, "received_units": tot_received_units,
        "end_in_transit": float(in_transit.sum()),
        "n_orders": tot_ord / ordering_cost,
        "eoq_cost_analytical": float(np.sqrt(2 * ordering_cost * annualD * h_year).sum()),
        "eoq_qty_analytical": float(EOQ.mean()),
        "daily_fill": daily_fill,
    }


if __name__ == "__main__":
    import pandas as pd, time
    t0 = time.time()

    print("SMOKE TEST 1 — Baseline vs Rule-based (fidelity=high, vol=med, disruption=low)")
    rows = [run_cell(ai_config=c, seed=1) for c in ("baseline", "rule")]
    df = pd.DataFrame(rows)[["ai_config", "service_level", "cost_efficiency", "stockout_events"]]
    print(df.to_string(index=False), "\n")

    print("SMOKE TEST 2 — Fidelity gradient (rule, vol=high, disruption=med)")
    rows = [run_cell(fidelity=f, ai_config="rule", volatility="high", disruption="med", seed=2)
            for f in ("low", "med", "high")]
    df = pd.DataFrame(rows)[["fidelity", "service_level", "cost_efficiency"]]
    print(df.to_string(index=False), "\n")

    print("SMOKE TEST 3 — Disruption gradient (rule, fidelity=high, vol=med)")
    rows = [run_cell(disruption=dz, ai_config="rule", seed=3) for dz in ("low", "med", "high")]
    df = pd.DataFrame(rows)[["disruption", "service_level", "cost_efficiency", "stockout_events"]]
    print(df.to_string(index=False), "\n")

    print(f"(engine ran in {time.time()-t0:.2f}s)")
