import hmac
import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from shopping_agent1.database import (
    get_agent_run_summary,
    initialize_database,
    list_recent_agent_runs,
)

load_dotenv()
st.set_page_config(page_title="Monitoring | Shopping Agent1", page_icon="📈", layout="wide")
initialize_database()

st.title("Agent Monitoring")
st.caption("Operational performance for recent shopping-agent runs")

admin_password = os.getenv("ADMIN_DASHBOARD_PASSWORD", "")
if not admin_password:
    st.warning("Monitoring is locked. Configure ADMIN_DASHBOARD_PASSWORD in your .env file to enable admin access.")
    st.stop()

entered_password = st.text_input("Admin password", type="password")
if not hmac.compare_digest(entered_password, admin_password):
    st.info("Enter the admin password to view monitoring data.")
    st.stop()

summary = get_agent_run_summary()
runs = list_recent_agent_runs(limit=100)

if not summary["total_runs"]:
    st.info("No agent runs have been recorded yet. Send a shopping request in the app, then return here.")
    st.stop()

metric_columns = st.columns(4)
metric_columns[0].metric("Agent runs", summary["total_runs"])
metric_columns[1].metric(
    "Average total request latency",
    f"{summary['average_latency_ms']:.0f} ms" if summary["average_latency_ms"] is not None else "N/A",
)
metric_columns[2].metric("Failed runs", summary["error_runs"])
metric_columns[3].metric(
    "Estimated cost",
    f"${summary['estimated_cost_usd']:.6f}"
    if summary["estimated_cost_usd"] is not None
    else "Not configured",
)

usage_columns = st.columns(3)
usage_columns[0].metric("Input tokens", f"{summary['total_input_tokens']:,}")
usage_columns[1].metric("Output tokens", f"{summary['total_output_tokens']:,}")
usage_columns[2].metric(
    "Average model-call latency",
    f"{summary['average_model_latency_ms']:.0f} ms"
    if summary["average_model_latency_ms"] is not None
    else "N/A",
)

st.subheader("Latency trend")
trend = pd.DataFrame([
    {
        "Run": f"#{run['id']}",
        "Total request latency (ms)": run["latency_ms"],
        "Model-call latency (ms)": run["model_latency_ms"],
    }
    for run in reversed(runs)
])
st.line_chart(trend.set_index("Run"))

st.subheader("Recent runs")
st.caption(
    "Showing the latest 100 runs. New requests do not collect per-request memory because "
    "Python allocation tracing is process-wide. Any populated legacy memory values are approximate."
)
run_rows = []
for run in runs:
    tools = json.loads(run["tools_json"])
    tool_names = ", ".join(dict.fromkeys(item["tool"] for item in tools)) or "None"
    memory_bytes = run["python_memory_peak_bytes"]
    run_rows.append({
        "Run": run["id"],
        "Time": run["created_at"],
        "User": run["user_id"],
        "Tools": tool_names,
        "Total ms": run["latency_ms"],
        "Model ms": run["model_latency_ms"],
        "Input tokens": run["input_tokens"],
        "Output tokens": run["output_tokens"],
        "Output tokens/s (end-to-end)": run["end_to_end_tokens_per_second"],
        "Legacy Python-traced peak MB (approx.)": round(memory_bytes / 1_048_576, 2) if memory_bytes is not None else None,
        "Cost USD": run["estimated_cost_usd"],
        "Error": run["error"],
    })
st.dataframe(run_rows, width="stretch", hide_index=True)

with st.expander("Tool timings by run"):
    for run in runs:
        tools = json.loads(run["tools_json"])
        if tools:
            with st.expander(f"Run #{run['id']} · {run['created_at']}"):
                st.dataframe(tools, width="stretch", hide_index=True)

st.caption(
    "Cost is estimated only when provider token rates are configured. Token counts depend on usage metadata returned by Google."
)
