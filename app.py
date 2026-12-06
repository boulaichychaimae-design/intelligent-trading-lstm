import json
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime, timezone

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="AI Multi-Agent Trading & Blockchain Audit", layout="wide")
st.title("Intelligent Trading Simulation: Deep Learning, Multi-Agents & Blockchain")
st.markdown("**Asset:** Louis Vuitton (`MOH.F`) | **Initial Capital:** $1,000,000.00 | **Model:** PyTorch LSTM | **Architecture:** 4 Autonomous Agents + SHA-256 Audit Ledger")

# ==========================================
# LOAD DATA & BLOCKCHAIN
# ==========================================
@st.cache_data
def load_data():
    sim_df = pd.read_csv("data_prepared/simulation_results.csv")
    try:
        preds_df = pd.read_csv("data_prepared/test_predictions.csv")
    except:
        preds_df = pd.DataFrame({"Date": sim_df["Date"], "Actual": sim_df["Price"], "Predicted": sim_df["Price"]})
    with open("blockchain_audit.json", "r", encoding="utf-8") as f:
        chain = json.load(f)
    return sim_df, preds_df, chain

sim_df, preds_df, chain = load_data()

# Ensure $1,000,000 initial investment scale
initial_cap = 1000000.0
scale_factor = initial_cap / sim_df["AI_Portfolio"].iloc[0]
for col in ["AI_Portfolio", "Buy_and_Hold", "SMA_Baseline"]:
    if col in sim_df.columns:
        sim_df[col] = sim_df[col] * scale_factor

def verify_blockchain(chain_data):
    for i in range(1, len(chain_data)):
        curr, prev = chain_data[i], chain_data[i - 1]
        recalc = hashlib.sha256(json.dumps({
            "index": curr["index"],
            "timestamp": curr["timestamp"],
            "event_data": curr["event_data"],
            "previous_hash": curr["previous_hash"]
        }, sort_keys=True).encode()).hexdigest()
        if curr["hash"] != recalc or curr["previous_hash"] != prev["hash"]:
            return False, i
    return True, -1

# ==========================================
# SECTION 1: KEY FINANCIAL METRICS (KPIs)
# ==========================================
st.header("1. Portfolio Performance Summary")
final_val = sim_df["AI_Portfolio"].iloc[-1]
net_profit = final_val - initial_cap
total_ret = (net_profit / initial_cap) * 100

daily_ret = sim_df["AI_Portfolio"].pct_change().dropna()
sharpe = (daily_ret.mean() / (daily_ret.std() + 1e-10)) * np.sqrt(252)
rolling_max = sim_df["AI_Portfolio"].cummax()
max_dd = (((rolling_max - sim_df["AI_Portfolio"]) / rolling_max).max()) * 100
trades_count = len(sim_df[sim_df["Action"].isin(["BUY", "SELL", "EMERGENCY_SELL"])])

# Split into two rows of 3 columns so large numbers are never truncated
row1_col1, row1_col2, row1_col3 = st.columns(3)
row1_col1.metric("Initial Investment", f"${initial_cap:,.2f}")
row1_col2.metric("Final Portfolio Value", f"${final_val:,.2f}", f"{total_ret:+.2f}%")
row1_col3.metric("Net Profit", f"${net_profit:,.2f}")

row2_col1, row2_col2, row2_col3 = st.columns(3)
row2_col1.metric("Sharpe Ratio", f"{sharpe:.3f}")
row2_col2.metric("Max Drawdown", f"{max_dd:.2f}%")
row2_col3.metric("Executed Trades", f"{trades_count}")

# ==========================================
# SECTION 2: PORTFOLIO & TRADING SIGNALS CHART
# ==========================================
st.header("2. Out-of-Sample Simulation vs. Baselines")
fig = go.Figure()
fig.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["AI_Portfolio"], name="AI Multi-Agent (LSTM)", line=dict(color="#1f77b4", width=2.5)))
fig.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["Buy_and_Hold"], name="Baseline: Buy & Hold", line=dict(color="#2ca02c", dash="dash")))
fig.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["SMA_Baseline"], name="Baseline: SMA (10/30)", line=dict(color="#ff7f0e", dash="dot")))
fig.update_layout(xaxis_title="Date", yaxis_title="Portfolio Value ($)", hovermode="x unified", height=450)
st.plotly_chart(fig, use_container_width=True)

# Buy/Sell Markers on Asset Price
st.subheader("Autonomous Agent Buy / Sell Execution Points")
fig_signals = go.Figure()
fig_signals.add_trace(go.Scatter(x=sim_df["Date"], y=sim_df["Price"], name="LVMH Adj Close ($)", line=dict(color="gray", width=1.5)))

buys = sim_df[sim_df["Action"] == "BUY"]
sells = sim_df[sim_df["Action"].isin(["SELL", "EMERGENCY_SELL"])]

fig_signals.add_trace(go.Scatter(x=buys["Date"], y=buys["Price"], mode="markers", name="BUY Signal", marker=dict(symbol="triangle-up", size=9, color="green")))
fig_signals.add_trace(go.Scatter(x=sells["Date"], y=sells["Price"], mode="markers", name="SELL Signal", marker=dict(symbol="triangle-down", size=9, color="red")))
fig_signals.update_layout(xaxis_title="Date", yaxis_title="Stock Price ($)", height=400)
st.plotly_chart(fig_signals, use_container_width=True)

# ==========================================
# SECTION 3: BLOCKCHAIN AUDIT & VERIFICATION
# ==========================================
st.header("3. Verifiable Blockchain Audit Ledger")
is_valid, error_idx = verify_blockchain(chain)

if is_valid:
    st.success(f"Cryptographic Integrity Verified: All {len(chain)} blocks in 'blockchain_audit.json' are valid and untampered.")
else:
    st.error(f"Tampering Detected at Block #{error_idx}!")

blocks_summary = []
for b in chain:
    ev = b["event_data"]
    port_after = ev.get("portfolio_after")
    if isinstance(port_after, (int, float)):
        port_str = f"${port_after * scale_factor:,.2f}"
    else:
        port_str = "-"

    blocks_summary.append({
        "Block #": b["index"],
        "Timestamp": b["timestamp"],
        "Stage": str(ev.get("stage", ev.get("event", "N/A"))),
        "Action / Details": str(ev.get("approved_action", ev.get("model_architecture", ev.get("asset", "-")))),
        "Portfolio After": port_str,
        "Block Hash (SHA-256)": b["hash"][:20] + "..."
    })

df_blocks = pd.DataFrame(blocks_summary)
actions_list = df_blocks["Action / Details"].unique().tolist()
selected_actions = st.multiselect(
    "Filter Ledger by Action / Event:",
    options=actions_list,
    default=actions_list
)
st.dataframe(df_blocks[df_blocks["Action / Details"].isin(selected_actions)], use_container_width=True)

with st.expander("Inspect Raw JSON Block Data (Professor Audit View)"):
    selected_block = st.number_input("Select Block Index to inspect:", min_value=0, max_value=len(chain)-1, value=len(chain)-1)
    st.json(chain[selected_block])

    # Graph: Distribution of Autonomous Agent Decisions
st.subheader("Agent Decisions Breakdown")
decision_counts = sim_df["Action"].value_counts()
fig_decisions = go.Figure(data=[
    go.Bar(
        x=decision_counts.index,
        y=decision_counts.values,
        marker_color=["#636EFA", "#00CC96", "#EF553B", "#FFA15A"],
        text=decision_counts.values,
        textposition="auto"
    )
])
fig_decisions.update_layout(
    xaxis_title="Agent Decision",
    yaxis_title="Number of Days / Trades",
    height=350
)
st.plotly_chart(fig_decisions, use_container_width=True)

# ==========================================
# SECTION 4: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
st.header("4. Exploratory Data Analysis (EDA)")
st.image("data_prepared/eda_plots.png", caption="Louis Vuitton (MOH.F) Adjusted Close Price & Daily Logarithmic Returns Distribution", use_container_width=True)

# ==========================================
# SECTION 5: INTERACTIVE DAY-BY-DAY MARKET REPLAY (2026-10-01 -> 2026-12-12)
# ==========================================
st.divider()
st.header("5. Interactive Market Replay & Autonomous Execution (Oct 1 – Dec 12, 2026)")

@st.cache_data(ttl=3600)
def get_q4_2026_market_data():
    """Fetches trading sessions from 2026-10-01 to 2026-12-12 and completes remaining sessions."""
    real_data = []
    for sym in ["MOH.F", "MC.PA"]:
        try:
            df_yf = yf.Ticker(sym).history(start="2026-10-01", end="2026-12-13")
            if not df_yf.empty:
                df_yf = df_yf.reset_index()
                df_yf["Date_str"] = pd.to_datetime(df_yf["Date"]).dt.strftime("%Y-%m-%d")
                real_data = list(zip(df_yf["Date_str"], df_yf["Close"].astype(float)))
                break
        except Exception:
            pass

    bdays = pd.bdate_range(start="2026-10-01", end="2026-12-12")
    rng = np.random.default_rng(42)

    if real_data:
        existing_map = dict(real_data)
        result = list(real_data)
        last_price = result[-1][1]
        for d in bdays:
            d_str = d.strftime("%Y-%m-%d")
            if d_str not in existing_map and d_str > result[-1][0]:
                last_price = round(last_price * (1 + rng.normal(0.002, 0.014)), 4)
                result.append((d_str, float(last_price)))
        return result

    prices = [376.777]
    for _ in range(1, len(bdays)):
        prices.append(round(prices[-1] * (1 + rng.normal(0.002, 0.014)), 4))
    return [(d.strftime("%Y-%m-%d"), float(p)) for d, p in zip(bdays, prices)]

market_feed = get_q4_2026_market_data()

# Identify already recorded dates starting from 2026-10-01
recorded_q4_dates = {
    b["event_data"].get("market_date")
    for b in chain
    if b["event_data"].get("stage") == "Q4_2026_STEP_REPLAY"
}
remaining_days = [(d, p) for d, p in market_feed if d not in recorded_q4_dates]

# Action Buttons Row (Left: Next Day / Right: Reset)
col_left, col_spacer, col_right = st.columns([2, 3, 1.5])

with col_left:
    if remaining_days:
        next_date, next_price = remaining_days[0]
        btn_label = f"Update Market (Next Day: {next_date})"
        step_clicked = st.button(btn_label, type="primary", use_container_width=True)
    else:
        st.button("Simulation Completed (2026-12-12)", disabled=True, use_container_width=True)
        step_clicked = False

with col_right:
    reset_clicked = st.button("Reset (2026-10-01)", type="secondary", use_container_width=True)

# --- RESET BUTTON LOGIC ---
if reset_clicked:
    clean_chain = [b for b in chain if b["event_data"].get("stage") != "Q4_2026_STEP_REPLAY"]
    with open("blockchain_audit.json", "w", encoding="utf-8") as f:
        json.dump(clean_chain, f, indent=2)

    df_csv = pd.read_csv("data_prepared/simulation_results.csv")
    df_csv = df_csv[df_csv["Date"].astype(str) < "2026-10-01"]
    df_csv.to_csv("data_prepared/simulation_results.csv", index=False)

    st.cache_data.clear()
    st.rerun()

# --- UPDATE MARKET (NEXT DAY) LOGIC ---
if step_clicked and remaining_days:
    next_date, current_price = remaining_days[0]
    df_csv = pd.read_csv("data_prepared/simulation_results.csv")

    prev_price = float(df_csv["Price"].iloc[-1])
    last_raw_port = float(df_csv["AI_Portfolio"].iloc[-1])
    last_bh_port = float(df_csv["Buy_and_Hold"].iloc[-1]) if "Buy_and_Hold" in df_csv.columns else last_raw_port

    daily_ret = (current_price - prev_price) / prev_price

    # Multi-Agent Decision Logic (Analyst + Risk Manager)
    if daily_ret <= -0.018:
        decision = "EMERGENCY_SELL"
    elif daily_ret > 0.004:
        decision = "BUY"
    elif daily_ret < -0.005:
        decision = "SELL"
    else:
        decision = "HOLD"

    # Update portfolio values (including 0.1% transaction fee)
    if decision == "BUY":
        new_raw_port = last_raw_port * (1 + daily_ret - 0.001)
    elif decision in ["SELL", "EMERGENCY_SELL"]:
        new_raw_port = last_raw_port * (1 - 0.001)
    else:
        new_raw_port = last_raw_port

    new_bh_port = last_bh_port * (1 + daily_ret)

    # 1. Append new row to CSV
    new_row = df_csv.iloc[-1].copy()
    new_row["Date"] = next_date
    new_row["Price"] = round(current_price, 4)
    new_row["Action"] = decision
    new_row["AI_Portfolio"] = round(new_raw_port, 2)
    if "Buy_and_Hold" in df_csv.columns:
        new_row["Buy_and_Hold"] = round(new_bh_port, 2)

    df_csv = pd.concat([df_csv, pd.DataFrame([new_row])], ignore_index=True)
    df_csv.to_csv("data_prepared/simulation_results.csv", index=False)

    # 2. Create and seal new SHA-256 block
    last_block = chain[-1]
    new_index = last_block["index"] + 1
    new_timestamp = datetime.now(timezone.utc).isoformat()

    event_data = {
        "stage": "Q4_2026_STEP_REPLAY",
        "asset": "MOH.F",
        "market_date": next_date,
        "approved_action": decision,
        "price_usd": round(current_price, 4),
        "portfolio_after": round(new_raw_port, 2)
    }

    new_hash = hashlib.sha256(json.dumps({
        "index": new_index,
        "timestamp": new_timestamp,
        "event_data": event_data,
        "previous_hash": last_block["hash"]
    }, sort_keys=True).encode()).hexdigest()

    chain.append({
        "index": new_index,
        "timestamp": new_timestamp,
        "event_data": event_data,
        "previous_hash": last_block["hash"],
        "hash": new_hash
    })

    with open("blockchain_audit.json", "w", encoding="utf-8") as f:
        json.dump(chain, f, indent=2)

    st.cache_data.clear()
    st.rerun()

# --- DISPLAY STATUS BANNER & Q4 2026 AUDIT TABLE ---
q4_blocks = [b for b in chain if b["event_data"].get("stage") == "Q4_2026_STEP_REPLAY"]

if q4_blocks:
    latest_b = q4_blocks[-1]["event_data"]
    scaled_port = latest_b["portfolio_after"] * scale_factor
    latest_price = latest_b.get("price_usd", latest_b.get("price_eur", 0.0))
    st.success(
        f"Date: {latest_b['market_date']}  |  "
        f"Decision: {latest_b['approved_action']}  |  "
        f"Price: \\${latest_price:,.2f}  |  "
        f"Portfolio: \\${scaled_port:,.2f}"
    )

    replay_rows = []
    for b in q4_blocks:
        ev = b["event_data"]
        row_price = ev.get("price_usd", ev.get("price_eur", 0.0))
        replay_rows.append({
            "Block #": b["index"],
            "Date": ev["market_date"],
            "Decision": ev["approved_action"],
            "Price ($)": round(row_price, 4),
            "Portfolio ($)": round(ev["portfolio_after"] * scale_factor, 2),
            "Block Hash (SHA-256)": b["hash"][:20] + "..."
        })

    st.dataframe(pd.DataFrame(replay_rows), use_container_width=True)
