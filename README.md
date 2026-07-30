# AI-Enabled Digital Twin — Supply Chain Replenishment Simulator

Interactive, reproducible companion to the DBA dissertation *"AI-Enabled Digital Twin Systems
for E-Commerce Supply Chain Replenishment"* (Aditya Singh, Golden Gate University).

Set the model parameters in the interface and run the simulation to reproduce or extend the
experiment. No installation is required to use the hosted app — just open the link.

**Files**
- `app.py` — the Streamlit application
- `sim_core.py` — the simulation engine
- `results/dqn_policy.npz` — the trained reinforcement-learning policy
- `requirements.txt` — runtime dependencies (lightweight; no deep-learning framework needed at run time)

**Run locally:** `pip install -r requirements.txt && streamlit run app.py`
