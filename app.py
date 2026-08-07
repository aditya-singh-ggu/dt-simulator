"""
AI-Enabled Digital-Twin Replenishment — 3-Echelon Simulation (Streamlit).

Faithful companion to the DBA dissertation (Aditya Singh, Golden Gate University).
Reproduces the approved experimental design: a true three-echelon supply chain
(50 suppliers -> 10 distribution centres -> 100 fulfilment nodes), 10,000 SKUs whose
demand is calibrated from the real M5 Forecasting and UCI Online Retail datasets, and an
echelon-stock (Clark & Scarf, 1960) replenishment policy under four AI configurations.

Each run generates GENUINE primary observations that the committee can inspect and
download. Launch:  streamlit run app.py
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim3e import run3e


@st.cache_data
def _load_real_ref():
    """Real M5/UCI empirical demand pool + the model's sampled SKU means (for calibration check)."""
    here = os.path.dirname(__file__)
    ref = np.load(os.path.join(here, "real_reference.npz"))
    dm = np.load(os.path.join(here, "demand_params.npz"))
    return (ref["pool"], ref["emp_cv"], dm["sku_mean"], int(ref["n_m5"]), int(ref["n_uci"]))

st.set_page_config(page_title="Digital-Twin 3-Echelon Replenishment Simulator | Aditya Singh",
                   layout="wide")
st.title("AI-Enabled Digital Twin — 3-Echelon Supply-Chain Replenishment")
st.markdown("##### Developed by **Aditya Singh** · Doctor of Business Administration · "
            "Golden Gate University")
st.caption("A custom simulation platform built for this dissertation. Set the parameters, "
           "run the model, and download the primary data it generates.")


# ------------------------------------------------------------------ access gate
def _check_password():
    """Restrict access until the dissertation is released. The password lives in Streamlit
    Secrets (Settings -> Secrets), never in this public code."""
    try:
        correct = st.secrets["app_password"]
    except Exception:
        st.error("🔒 This application is access-restricted. "
                 "(Administrator: add `app_password` under Settings → Secrets in Streamlit Cloud.)")
        return False
    if st.session_state.get("auth_ok"):
        return True
    st.info("🔒 This tool is private until the dissertation is released. "
            "Please enter the access password to continue.")
    pw = st.text_input("Access password", type="password")
    if pw:
        if pw == correct:
            st.session_state["auth_ok"] = True
            return True
        st.error("Incorrect password.")
    return False


if not _check_password():
    st.stop()

# ------------------------------------------------------------------ provenance note
with st.expander("ℹ️  About this model & the data it generates (please read)"):
    st.markdown(
        "**Design.** A discrete, daily-time-step simulation of a **true three-echelon** network — "
        "50 suppliers → 10 distribution centres → 100 fulfilment nodes — coordinated by the "
        "**echelon-stock base-stock / (s,S) policy** (Clark & Scarf, 1960). Replenishment lead "
        "times are 7 / 2 / 1 days across the three tiers.\n\n"
        "**Demand is real-data-calibrated.** The 10,000 SKU mean-demand rates are sampled from an "
        "empirical pool built from the **M5 Forecasting** (30,490 Walmart series) and **UCI Online "
        "Retail** datasets; day-to-day variation follows a gamma process whose coefficient of "
        "variation is set by the chosen volatility band.\n\n"
        "**Fidelity** is operationalised as the *freshness* of the digital twin's state information "
        "(high = real-time, low = stale/latent), matching the dissertation's construct.\n\n"
        "**Four AI configurations.** `baseline` (reactive, no twin) · `rule` (classical echelon (s,S)) "
        "· `rl` (Deep Q-Network adaptive safety stock) · `hybrid` (RL floored by the rule).\n\n"
        "**Primary data.** Every run is a genuine, reproducible observation. Use *Compare all 4* to "
        "regenerate the study's evidence, or *Single configuration* to probe one cell, and download "
        "the results as CSV.")

with st.expander("📖  What do the settings mean? (plain-language guide)"):
    st.markdown(
        "**Digital-twin fidelity — how fresh is the twin's information?**\n"
        "- **High** = real-time visibility. The twin sees the true stock level *right now* "
        "(live sensors / continuous data feeds).\n"
        "- **Medium** = about a one-day lag. Decisions are made on *yesterday's* picture "
        "(overnight batch updates).\n"
        "- **Low** = about a two-day lag. Decisions are made on *stale, two-day-old* data — the "
        "planner is effectively driving while looking in the rear-view mirror.\n\n"
        "**Demand volatility — how erratic is customer demand?** (coefficient of variation, from real data)\n"
        "- **Low** (CV 0.3–0.5) = steady staples, e.g. milk or toilet paper — predictable day to day.\n"
        "- **Medium** (CV 0.6–0.9) = typical retail items with moderate ups and downs.\n"
        "- **High** (CV 1.0–1.5) = spiky, hard-to-predict items — fashion, promotions, viral products.\n\n"
        "**Supply disruption intensity — how often does supply break down?**\n"
        "- **Low** = rare, minor supplier delays.\n"
        "- **Medium** = occasional moderate delays or capacity shocks.\n"
        "- **High** = frequent, severe disruptions — supplier outages, port closures, logistics breakdowns.\n\n"
        "**AI decision configuration — who decides how much to order?**\n"
        "- **Baseline** = no twin; simply reacts after stock runs low (the 'do nothing smart' floor).\n"
        "- **Rule (s,S)** = the classical, mathematically optimal echelon policy (Clark & Scarf, 1960).\n"
        "- **RL** = a Deep Q-Network that *learns* how much safety stock to hold.\n"
        "- **Hybrid** = the RL learner, but never allowed to drop below the rule's safe level.")

# ------------------------------------------------------------------ sidebar inputs
sb = st.sidebar
sb.header("Experiment parameters")
mode = sb.radio("Mode", ["Compare all 4 configurations", "Single configuration"])

fidelity = sb.selectbox("Digital-twin fidelity", ["low", "med", "high"], index=2,
                        help="Information freshness. high = real-time; med ≈ 1-day lag; "
                             "low ≈ 2-day-old (stale) data. See the plain-language guide above.")
volatility = sb.selectbox("Demand volatility", ["low", "med", "high"], index=1,
                          help="How erratic demand is (from real data). low = steady staples "
                               "(CV 0.3–0.5); med = typical (0.6–0.9); high = spiky (1.0–1.5).")
disruption = sb.selectbox("Supply disruption intensity", ["low", "med", "high"], index=0,
                          help="Supply reliability. low = rare minor delays; med = occasional "
                               "shocks; high = frequent severe outages.")
if mode == "Single configuration":
    ai_config = sb.selectbox("AI decision configuration",
                             ["baseline", "rule", "rl", "hybrid"], index=1)

n_sku = sb.slider("Number of SKUs", 500, 10000, 3000, step=500,
                  help="Full study uses 10,000. Fewer SKUs run faster in the browser.")
T = sb.slider("Horizon (days)", 90, 365, 365, step=5)
reps = sb.slider("Replications (averaged)", 1, 20, 3)
seed = sb.number_input("Base random seed", value=42, step=1)

with sb.expander("Advanced: cost parameters"):
    price = st.number_input("Unit price ($)", value=50.0, step=5.0)
    holding_rate = st.number_input("Holding cost rate (per year)", value=0.25, step=0.05, format="%.2f")
    ordering_cost = st.number_input("Ordering cost ($/order)", value=100.0, step=10.0)
    shortage_cost = st.number_input("Shortage cost ($/unit)", value=50.0, step=5.0)
    z = st.number_input("Base safety-stock multiplier (z)", value=1.65, step=0.05, format="%.2f")

run = sb.button("▶  Run simulation", type="primary", width="stretch")

COMMON = dict(volatility=volatility, disruption=disruption, n_sku=n_sku, T=T,
              price=price, holding_rate=holding_rate, ordering_cost=ordering_cost,
              shortage_cost=shortage_cost, z=z)
NAMES = {"baseline": "Baseline (reactive)", "rule": "Rule-based echelon (s,S)",
         "rl": "Reinforcement Learning", "hybrid": "Hybrid (RL + safety floor)"}


def avg_runs(cfg):
    rows = [run3e(ai_config=cfg, fidelity=fidelity, seed=int(seed) + r, **COMMON)
            for r in range(reps)]
    m = lambda k: float(np.mean([x[k] for x in rows]))
    return {"config": NAMES[cfg], "cost_efficiency": m("cost_efficiency"),
            "service_level": m("service_level"), "stockout_events": m("stockout_events"),
            "shortage_units": m("shortage_units"), "holding": m("holding"),
            "ordering": m("ordering"), "shortage_cost": m("shortage_cost"),
            "daily_fill": np.mean([x["daily_fill"] for x in rows], axis=0)}


if not run:
    st.info("Set the parameters in the left panel, then click **Run simulation**.")
    st.stop()

with st.spinner(f"Running the 3-echelon model — {reps} replication(s) × {n_sku:,} SKUs…"):
    if mode == "Single configuration":
        results = [avg_runs(ai_config)]
    else:
        results = [avg_runs(c) for c in ["baseline", "rule", "rl", "hybrid"]]

# ------------------------------------------------------------------ palette & styling
CFG_COLOR = {"Baseline (reactive)": "#B4B2A9", "Rule-based echelon (s,S)": "#2a78d6",
             "Reinforcement Learning": "#1baf7a", "Hybrid (RL + safety floor)": "#4a3aa7"}
COMP_COLOR = {"Holding": "#2a78d6", "Ordering": "#eb6834", "Shortage": "#e34948"}
SHORT = {"Baseline (reactive)": "Baseline", "Rule-based echelon (s,S)": "Rule (s,S)",
         "Reinforcement Learning": "RL", "Hybrid (RL + safety floor)": "Hybrid"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.label.set_color(MUTED); ax.xaxis.label.set_color(MUTED)
    ax.title.set_color(INK); ax.title.set_fontsize(12); ax.title.set_fontweight("bold")
    ax.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.7); ax.set_axisbelow(True)


def _bar_labels(ax, xs, ys, fmt):
    for x, y in zip(xs, ys):
        ax.text(x, y, fmt.format(y), ha="center", va="bottom", fontsize=9,
                color=INK, fontweight="bold")


names = [r["config"] for r in results]
short = [SHORT[n] for n in names]
colors = [CFG_COLOR[n] for n in names]
costs_m = [r["cost_efficiency"] / 1e6 for r in results]
svc = [r["service_level"] for r in results]
best = min(results, key=lambda r: r["cost_efficiency"])
best_svc = max(results, key=lambda r: r["service_level"])
base = next((r for r in results if r["config"].startswith("Baseline")), None)

# ------------------------------------------------------------------ KPI cards
st.subheader("Key results — generated live from the 3-echelon model")
k = st.columns(4)
k[0].metric("Lowest-cost configuration", SHORT[best["config"]], f"${best['cost_efficiency']/1e6:.1f}M")
k[1].metric("Highest service level", SHORT[best_svc["config"]], f"{best_svc['service_level']:.2f}%")
if base is not None and best["config"] != base["config"]:
    saving = (base["cost_efficiency"] - best["cost_efficiency"]) / base["cost_efficiency"] * 100
    k[2].metric("Cost saving vs baseline", f"{saving:.0f}%", "lower cost", delta_color="off")
else:
    k[2].metric("Mean service (shown)", f"{np.mean(svc):.2f}%")
k[3].metric("Scale of this run", f"{n_sku:,} SKUs", f"{T} days × {reps} reps", delta_color="off")

# ------------------------------------------------------------------ analysis tabs
tabs = st.tabs(["📊 Summary", "💰 Cost analysis", "📈 Service analysis",
                "🧾 Cost breakdown", "🔬 Real-data check", "📥 Data & download"])

# --- Summary
with tabs[0]:
    tbl = pd.DataFrame([{
        "Configuration": r["config"],
        "Cost (M)": round(r["cost_efficiency"] / 1e6, 2),
        "Service %": round(r["service_level"], 2),
        "Stockout events": round(r["stockout_events"]),
        "vs baseline": ("—" if base is None or r["config"] == base["config"]
                        else f"{(base['cost_efficiency']-r['cost_efficiency'])/base['cost_efficiency']*100:+.0f}% cost")
    } for r in results])
    st.dataframe(tbl, width="stretch", hide_index=True)

    st.markdown("#### What the data shows (auto-generated, unedited)")
    d = {r["config"]: r for r in results}
    msgs = []
    if base is not None and best["config"] != base["config"]:
        sv = (base["cost_efficiency"] - best["cost_efficiency"]) / base["cost_efficiency"] * 100
        msgs.append(f"- **{SHORT[best['config']]}** achieved the lowest total cost "
                    f"(**${best['cost_efficiency']/1e6:.1f}M**) — a **{sv:.0f}% reduction** versus the "
                    f"reactive baseline — at **{best['service_level']:.1f}%** service.")
    rule = d.get("Rule-based echelon (s,S)")
    adv = [d[c] for c in ("Reinforcement Learning", "Hybrid (RL + safety floor)") if c in d]
    if rule and adv:
        ba = min(adv, key=lambda r: r["cost_efficiency"])
        diff = (ba["cost_efficiency"] - rule["cost_efficiency"]) / rule["cost_efficiency"] * 100
        if diff > 0.5:
            msgs.append(f"- Advanced AI did **not** improve on the classical rule: the best AI "
                        f"configuration ({SHORT[ba['config']]}) cost **{diff:.1f}% more** than the "
                        f"echelon (s,S) rule — consistent with the theoretical optimality of the "
                        f"base-stock policy (Clark & Scarf, 1960).")
        else:
            msgs.append(f"- Advanced AI ({SHORT[ba['config']]}) essentially **matched** the classical "
                        f"rule (within {abs(diff):.1f}% on cost) — no meaningful advantage.")
    msgs.append("- Every figure above is produced by the model at run time from real-data-calibrated "
                "demand; nothing is pre-computed. Change any parameter and re-run to verify.")
    st.markdown("\n".join(msgs))

# --- Cost analysis
with tabs[1]:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(short, costs_m, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
    _bar_labels(ax, short, costs_m, "${:.1f}M")
    ax.set_ylabel("total inventory cost ($M)"); ax.set_title("Total inventory cost by configuration")
    ax.set_ylim(0, max(costs_m) * 1.15); _style(ax)
    st.pyplot(fig)
    st.caption("Holding + ordering + shortage cost, lower is better. Bars are coloured by "
               "configuration; values are labelled directly.")

# --- Service analysis
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(short, svc, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
        _bar_labels(ax, short, svc, "{:.1f}%")
        ax.set_ylabel("service level (%)"); ax.set_title("Service level by configuration")
        ax.set_ylim(0, 108); _style(ax)
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        lo = max(0, min(r["daily_fill"].min() * 100 for r in results) - 5)
        for r in results:
            ax.plot(r["daily_fill"] * 100, color=CFG_COLOR[r["config"]],
                    linewidth=2, label=SHORT[r["config"]])
        ax.set_ylabel("daily service (%)"); ax.set_xlabel("day")
        ax.set_title("Service level over time"); ax.set_ylim(lo, 102)
        ax.legend(fontsize=8, frameon=False); _style(ax)
        st.pyplot(fig)
    st.caption("Left: average fill rate (full 0–100% axis, no truncation). "
               "Right: day-by-day service, showing stability and recovery.")

# --- Cost breakdown
with tabs[3]:
    c1, c2 = st.columns([3, 2])
    with c1:
        hold = [r["holding"] / 1e6 for r in results]
        order = [r["ordering"] / 1e6 for r in results]
        shortc = [r["shortage_cost"] / 1e6 for r in results]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.bar(short, hold, color=COMP_COLOR["Holding"], label="Holding", edgecolor="white", linewidth=1.2)
        ax.bar(short, order, bottom=hold, color=COMP_COLOR["Ordering"], label="Ordering", edgecolor="white", linewidth=1.2)
        ax.bar(short, shortc, bottom=[h + o for h, o in zip(hold, order)], color=COMP_COLOR["Shortage"],
               label="Shortage", edgecolor="white", linewidth=1.2)
        ax.set_ylabel("cost ($M)"); ax.set_title("Cost composition by configuration")
        ax.legend(fontsize=8, frameon=False); _style(ax)
        st.pyplot(fig)
    with c2:
        vals = [best["holding"], best["ordering"], best["shortage_cost"]]
        labs = ["Holding", "Ordering", "Shortage"]
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.pie(vals, labels=labs, autopct="%1.0f%%", startangle=90,
               colors=[COMP_COLOR[l] for l in labs],
               wedgeprops=dict(edgecolor="white", linewidth=2),
               textprops=dict(color=INK, fontsize=9))
        ax.set_title(f"Cost split — {SHORT[best['config']]}", color=INK, fontweight="bold", fontsize=11)
        st.pyplot(fig)
    st.caption("Where the money goes. The stacked bars compare composition across configurations; "
               "the pie details the lowest-cost configuration.")

# --- Real-data check
with tabs[4]:
    pool, emp_cv, sku_mean, n_m5, n_uci = _load_real_ref()
    st.markdown("#### Is the model's demand faithful to the real world?")
    st.markdown(
        f"The simulator's SKU demand rates are **sampled from real sales data** — an empirical pool "
        f"of **{len(pool):,} real product series** ({n_m5:,} from the M5 Walmart dataset, "
        f"{n_uci:,} from UCI Online Retail). The chart overlays the **real** demand distribution "
        f"with the **model's** demand: if the calibration is faithful, the two should coincide.")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        bins = np.linspace(0, 30, 40)
        ax.hist(pool, bins=bins, density=True, color="#B4B2A9", alpha=0.85,
                label=f"Real M5 + UCI data (n={len(pool):,})", edgecolor="white", linewidth=0.5)
        ax.hist(sku_mean, bins=bins, density=True, histtype="step", color="#2a78d6",
                linewidth=2.2, label="Model's demand (n=10,000)")
        ax.set_xlabel("mean daily demand (units per SKU)"); ax.set_ylabel("probability density")
        ax.set_title("Simulated demand vs real data"); ax.legend(fontsize=8, frameon=False)
        _style(ax)
        st.pyplot(fig)
    with c2:
        cmp = pd.DataFrame({
            "Statistic": ["Median", "Mean", "P10", "P90"],
            "Real data": [f"{np.median(pool):.2f}", f"{pool.mean():.2f}",
                          f"{np.percentile(pool, 10):.2f}", f"{np.percentile(pool, 90):.2f}"],
            "Model": [f"{np.median(sku_mean):.2f}", f"{sku_mean.mean():.2f}",
                      f"{np.percentile(sku_mean, 10):.2f}", f"{np.percentile(sku_mean, 90):.2f}"]})
        st.dataframe(cmp, width="stretch", hide_index=True)
        st.metric("Real demand variability (median CV)", f"{np.median(emp_cv):.2f}")
        st.caption("The volatility setting places each run's CV inside the range actually observed "
                   "in the real data (Low 0.3–0.5, Med 0.6–0.9, High 1.0–1.5).")
    st.caption("Transparency check: the model does not invent demand — it reproduces the demand "
               "distribution of real retail sales, so the primary data it generates is grounded in reality.")

# --- Data & download
with tabs[5]:
    full = pd.DataFrame([{
        "configuration": r["config"], "cost_total": round(r["cost_efficiency"], 2),
        "holding": round(r["holding"], 2), "ordering": round(r["ordering"], 2),
        "shortage_cost": round(r["shortage_cost"], 2),
        "service_level_pct": round(r["service_level"], 3),
        "stockout_events": round(r["stockout_events"]), "shortage_units": round(r["shortage_units"]),
        "fidelity": fidelity, "volatility": volatility, "disruption": disruption,
        "n_sku": n_sku, "horizon_days": T, "replications": reps} for r in results])
    st.markdown("**Summary — one row per configuration**")
    st.dataframe(full, width="stretch", hide_index=True)
    st.download_button("⬇  Download summary (CSV)", full.to_csv(index=False),
                       "primary_data_summary.csv", "text/csv", type="primary")

    daily = pd.DataFrame({"day": np.arange(1, len(results[0]["daily_fill"]) + 1)})
    for r in results:
        daily[f"service_pct__{SHORT[r['config']]}"] = np.round(r["daily_fill"] * 100, 4)
    st.markdown("**Raw daily service time-series — one row per simulated day**")
    st.dataframe(daily.head(12), width="stretch", hide_index=True)
    st.download_button("⬇  Download raw daily time-series (CSV)", daily.to_csv(index=False),
                       "primary_data_daily_timeseries.csv", "text/csv")
    st.caption("Two downloads: the per-configuration **summary**, and the full **day-by-day** service "
               "series — the raw primary data behind every chart. Re-running with the same seed "
               "reproduces both exactly.")

st.divider()
st.caption("Cost efficiency = holding + ordering + shortage cost (lower is better). Service level = "
           "fill rate across all 100 fulfilment nodes. Each value is averaged over the chosen "
           "replications and generated live by the faithful three-echelon model. "
           "Built by Aditya Singh, Golden Gate University.")
