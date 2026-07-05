"""
Visual dashboard for the benchmark results.

Run with:
    streamlit run dashboard.py
"""

import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="AI Evaluation Pipeline", layout="wide")
st.title("AI Model Evaluation Dashboard")

try:
    results_df = pd.read_csv("results.csv")
except FileNotFoundError:
    st.error("No results.csv found yet. Run `python pipeline.py` first to generate it.")
    st.stop()

st.caption(
    f"{len(results_df)} model responses across {results_df['model'].nunique()} models "
    f"and {results_df['question_id'].nunique()} questions."
)

summary = results_df.groupby("model").agg(
    avg_accuracy=("accuracy", "mean"),
    avg_faithfulness=("faithfulness", "mean"),
    avg_hallucination_risk=("hallucination_risk", "mean"),
    avg_latency_seconds=("latency_seconds", "mean"),
    total_cost_usd=("estimated_cost_usd", "sum"),
).round(2).reset_index()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Accuracy, Faithfulness & Hallucination Risk")
    melted = summary.melt(
        id_vars="model",
        value_vars=["avg_accuracy", "avg_faithfulness", "avg_hallucination_risk"],
        var_name="metric", value_name="score",
    )
    fig = px.bar(melted, x="model", y="score", color="metric", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Average Latency (seconds)")
    fig2 = px.bar(summary, x="model", y="avg_latency_seconds")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Cost Summary")
st.dataframe(summary[["model", "total_cost_usd"]], use_container_width=True)

st.subheader("Raw Results")
st.dataframe(results_df, use_container_width=True)
