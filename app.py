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
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sim3e import run3e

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

# ------------------------------------------------------------------ sidebar inputs
sb = st.sidebar
sb.header("Experiment parameters")
mode = sb.radio("Mode", ["Compare all 4 configurations", "Single configuration"])

fidelity = sb.selectbox("Digital-twin fidelity", ["low", "med", "high"], index=2,
                        help="Freshness of the twin's information (low = stale, high = real-time).")
volatility = sb.selectbox("Demand volatility", ["low", "med", "high"], index=1)
disruption = sb.selectbox("Supply disruption intensity", ["low", "med", "high"], index=0)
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

run = sb.button("▶  Run simulation", type="primary", use_container_width=True)

COMMON = dict(volatility=volatility, disruption=disruption, n_sku=n_sku, T=T,
              price=price, holding_rate=holding_rate, ordering_cost=ordering_cost,
              shortage_cost=shortage_cost, z=z)
NAMES = {"baseline": "Baseline (reactive)", "rule": "Rule-based echelon (s,S)",
         "rl": "Reinforcement Learning", "hybrid": "Hybrid (RL + safety floor)"}


def avg_runs(cfg):
    rows = [run3e(ai_config=cfg, fidelity=fidelity, seed=int(seed) + r, **COMMON)
            for r in range(reps)]
    return {
        "config": NAMES[cfg],
        "cost_efficiency": float(np.mean([x["cost_efficiency"] for x in rows])),
        "service_level": float(np.mean([x["service_level"] for x in rows])),
        "stockout_events": float(np.mean([x["stockout_events"] for x in rows])),
        "daily_fill": np.mean([x["daily_fill"] for x in rows], axis=0),
    }


if not run:
    st.info("Set the parameters in the left panel, then click **Run simulation**.")
    st.stop()

with st.spinner(f"Running the 3-echelon model — {reps} replication(s) × {n_sku:,} SKUs…"):
    if mode == "Single configuration":
        results = [avg_runs(ai_config)]
    else:
        results = [avg_runs(c) for c in ["baseline", "rule", "rl", "hybrid"]]

table = pd.DataFrame([{k: r[k] for k in ("config", "cost_efficiency", "service_level",
                                         "stockout_events")} for r in results])
table_disp = table.copy()
table_disp["cost_efficiency"] = (table_disp["cost_efficiency"] / 1e6).round(2)
table_disp["service_level"] = table_disp["service_level"].round(2)
table_disp["stockout_events"] = table_disp["stockout_events"].round(0)
table_disp.columns = ["Configuration", "Cost (millions)", "Service level %", "Stockout events"]

st.subheader("Results — primary data")
st.dataframe(table_disp, use_container_width=True, hide_index=True)
st.download_button("⬇  Download results (CSV)", table.to_csv(index=False),
                   "primary_data_results.csv", "text/csv")

c1, c2 = st.columns(2)
with c1:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(table_disp["Configuration"], table_disp["Cost (millions)"], color="#534AB7")
    ax.set_ylabel("cost (millions)"); ax.set_title("Total inventory cost"); ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)
with c2:
    fig2, ax2 = plt.subplots(figsize=(6, 3.4))
    for r in results:
        ax2.plot(r["daily_fill"] * 100, label=r["config"])
    ax2.set_ylabel("daily service %"); ax2.set_xlabel("day"); ax2.set_title("Service level over time")
    ax2.legend(fontsize=7); ax2.set_ylim(0, 102)
    st.pyplot(fig2)

st.caption("Cost efficiency = holding + ordering + shortage cost (lower is better). "
           "Service level = fill rate across all fulfilment nodes. Each row is averaged over the "
           "chosen replications, generated live by the three-echelon model.")
