"""
DBA Simulation — reproducibility application (Streamlit).

Lets anyone reproduce or extend the experiment from their own computer by setting the model
parameters in the interface and running the simulation. Runs on Windows and macOS.

Launch:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sim_core import run_cell

st.set_page_config(page_title="AI Digital-Twin Replenishment Simulator", layout="wide")
st.title("AI-Enabled Digital Twin — Supply Chain Replenishment Simulator")
st.caption("Set the parameters, run the experiment, and inspect the results. "
           "Reproducible companion to the DBA dissertation (Aditya Singh, Golden Gate University).")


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

n_sku = sb.slider("Number of SKUs", 200, 3000, 1000, step=100)
T = sb.slider("Horizon (days)", 90, 365, 365, step=5)
reps = sb.slider("Replications (averaged)", 1, 30, 5)
seed = sb.number_input("Base random seed", value=42, step=1)

with sb.expander("Advanced: cost & lead-time parameters"):
    price = st.number_input("Unit price ($)", value=50.0, step=5.0)
    holding_rate = st.number_input("Holding cost rate (per year)", value=0.25, step=0.05, format="%.2f")
    ordering_cost = st.number_input("Ordering cost ($/order)", value=100.0, step=10.0)
    shortage_cost = st.number_input("Shortage cost ($/unit)", value=50.0, step=5.0)
    base_L = st.number_input("Base lead time (days)", value=7, step=1)

run = sb.button("▶  Run simulation", type="primary", use_container_width=True)

COMMON = dict(volatility=volatility, disruption=disruption, n_sku=n_sku, T=T,
              price=price, holding_rate=holding_rate, ordering_cost=ordering_cost,
              shortage_cost=shortage_cost, base_L=int(base_L))
NAMES = {"baseline": "Baseline (reactive)", "rule": "Rule-based (s,S)",
         "rl": "Reinforcement Learning", "hybrid": "Hybrid (RL + safety stock)"}


def avg_runs(cfg):
    rows = [run_cell(ai_config=cfg, fidelity=fidelity, seed=int(seed) + r, **COMMON)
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

with st.spinner(f"Running {reps} replication(s)…"):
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

st.subheader("Results")
st.dataframe(table_disp, use_container_width=True, hide_index=True)
st.download_button("⬇  Download results (CSV)", table.to_csv(index=False),
                   "simulation_results.csv", "text/csv")

c1, c2 = st.columns(2)
with c1:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(table_disp["Configuration"], table_disp["Cost (millions)"], color="#534AB7")
    ax.set_ylabel("cost (millions)"); ax.set_title("Inventory cost"); ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)
with c2:
    fig2, ax2 = plt.subplots(figsize=(6, 3.4))
    for r in results:
        ax2.plot(r["daily_fill"] * 100, label=r["config"])
    ax2.set_ylabel("daily service %"); ax2.set_xlabel("day"); ax2.set_title("Service level over time")
    ax2.legend(fontsize=7); ax2.set_ylim(0, 102)
    st.pyplot(fig2)

st.caption("Cost efficiency = holding + ordering + shortage cost (lower is better). "
           "Service level = fill rate. Each bar/line is averaged over the chosen replications.")
