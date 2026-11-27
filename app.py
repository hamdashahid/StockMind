"""Interactive StockMind presentation dashboard."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from agents import (  # noqa: E402
    FUNDAMENTAL,
    RISK,
    SENTIMENT,
    TECHNICAL,
    CompanyMemory,
    DevilAdvocate,
    ManagerAgent,
    SpecialistAgent,
)

DATA_PATH = ROOT / "data" / "stockmind_synthetic.csv"
RESULTS_PATH = ROOT / "results" / "evaluation_results.json"
PREDICTIONS_PATH = ROOT / "results" / "test_predictions.csv"
MODEL_PATH = ROOT / "models"

st.set_page_config(
    page_title="StockMind | Agentic Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #edf3fa; --muted: #8e9bac; --line: rgba(165,184,204,.14);
        --panel: rgba(17,26,38,.78); --mint: #78f0c0; --blue: #79b8ff;
        --amber: #ffc477; --red: #ff8291;
    }
    html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }
    .stApp {
        background:
          radial-gradient(ellipse at 74% -10%, rgba(35,108,119,.19), transparent 34%),
          radial-gradient(ellipse at 4% 18%, rgba(58,79,144,.12), transparent 30%),
          #080d14;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(8,13,20,.62); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1520 0%, #0a1018 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #b7c3d1; }
    .block-container { max-width: 1420px; padding-top: 2rem; padding-bottom: 4rem; }
    h1, h2, h3 { font-family: 'Segoe UI', Arial, sans-serif !important; color: var(--ink) !important; }
    p, li { color: #b5c1cf; }
    code, .mono { font-family: Consolas, monospace; }
    div[data-testid="stMetric"] {
        background: var(--panel); border: 1px solid var(--line); border-radius: 14px;
        padding: 16px 18px; min-height: 112px;
    }
    div[data-testid="stMetricLabel"] { color: #9aa8b8; }
    div[data-testid="stMetricValue"] { color: #eef5fb; font-family: 'Segoe UI', Arial, sans-serif; }
    .hero {
        position: relative; overflow: hidden; border: 1px solid rgba(120,240,192,.2);
        border-radius: 22px; padding: 28px 32px; margin: 4px 0 22px;
        background: linear-gradient(120deg, rgba(20,41,49,.92), rgba(15,24,36,.94) 56%, rgba(26,35,55,.86));
    }
    .hero:after {
        content: ''; position:absolute; width:260px; height:260px; right:-70px; top:-130px;
        border:1px solid rgba(120,240,192,.2); border-radius:50%;
        box-shadow:0 0 0 28px rgba(120,240,192,.025), 0 0 0 58px rgba(120,240,192,.02);
    }
    .eyebrow { color: var(--mint); font: 500 11px Consolas,monospace; letter-spacing: .16em; text-transform: uppercase; }
    .hero h1 { font-size: clamp(30px, 4vw, 46px); letter-spacing: -.045em; margin: 10px 0 8px; }
    .hero p { color: #b6c4d2; max-width: 690px; margin: 0; font-size: 15px; }
    .badge {
        display:inline-flex; align-items:center; gap:8px; padding:7px 11px; border-radius:99px;
        background:rgba(255,196,119,.09); border:1px solid rgba(255,196,119,.26);
        color:#ffd39b; font:500 10px Consolas,monospace; letter-spacing:.1em;
    }
    .dot { width:7px; height:7px; border-radius:50%; background:var(--amber); box-shadow:0 0 10px var(--amber); }
    .panel {
        background: var(--panel); border: 1px solid var(--line); border-radius: 16px;
        padding: 20px 22px; margin-bottom: 14px;
    }
    .panel-title { color:#e7eef6; font:600 16px 'Segoe UI',Arial,sans-serif; margin-bottom:4px; }
    .panel-caption { color:#8190a1; font-size:12px; margin-bottom:16px; }
    .stat-label { color:#91a0b0; text-transform:uppercase; font:500 10px Consolas,monospace; letter-spacing:.12em; }
    .stat-value { color:#f0f5fa; font:600 25px 'Segoe UI',Arial,sans-serif; margin-top:7px; }
    .stat-foot { color:#77879a; font-size:11px; margin-top:5px; }
    .agent-card {
        border:1px solid var(--line); border-radius:13px; padding:16px;
        background:rgba(21,31,44,.68); min-height:145px;
    }
    .agent-name { color:#dce7f1; font:600 13px 'Segoe UI',Arial,sans-serif; }
    .agent-value { color:var(--mint); font:600 25px 'Segoe UI',Arial,sans-serif; margin:12px 0 6px; }
    .agent-note { color:#91a0b0; font-size:11px; }
    .decision {
        border-radius:15px; padding:20px 22px; border:1px solid rgba(120,240,192,.26);
        background:linear-gradient(110deg,rgba(31,83,70,.30),rgba(17,28,38,.85));
    }
    .decision.hold { border-color:rgba(255,196,119,.26); background:linear-gradient(110deg,rgba(92,62,31,.22),rgba(17,28,38,.85)); }
    .decision-title { font:600 30px 'Segoe UI',Arial,sans-serif; color:var(--mint); }
    .decision-title.hold { color:var(--amber); }
    .notice { border-left:3px solid var(--amber); background:rgba(255,196,119,.07); padding:12px 15px; border-radius:0 9px 9px 0; color:#d5c6ae; font-size:12px; }
    .sidebar-brand { font:700 21px 'Segoe UI',Arial,sans-serif; color:#f0f5fa; letter-spacing:-.04em; }
    .sidebar-brand span { color:var(--mint); }
    .sidebar-caption { color:#7f8ea0; font:10px Consolas,monospace; letter-spacing:.12em; margin:3px 0 24px; }
    div.stButton > button, div[data-testid="stFormSubmitButton"] button {
        border:1px solid rgba(120,240,192,.35); background:linear-gradient(135deg,#83f2c3,#55c9a7);
        color:#092018; border-radius:9px; font-weight:700; padding:.62rem 1.1rem;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] button:hover {
        border-color:#9bffd8; background:#9bffd8; color:#092018;
    }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
        background:rgba(12,19,28,.8); border-color:var(--line);
    }
    hr { border-color:var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts():
    required = [DATA_PATH, RESULTS_PATH, PREDICTIONS_PATH]
    required.extend(MODEL_PATH / f"{name}_model.joblib" for name in
                    ("fundamental", "technical", "sentiment", "risk", "baseline"))
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required StockMind artifacts are missing: " + ", ".join(str(p) for p in missing)
            + ". Run `python run_all.py` from the project root first."
        )

    frame = pd.read_csv(DATA_PATH, parse_dates=["date"])
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["date"])
    with RESULTS_PATH.open(encoding="utf-8") as file:
        results = json.load(file)
    models = {
        name: joblib.load(MODEL_PATH / f"{name}_model.joblib")["model"]
        for name in ("fundamental", "technical", "sentiment", "risk", "baseline")
    }
    return frame, predictions, results, models


try:
    data, predictions, results, models = load_artifacts()
except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
    st.error(f"Could not load the StockMind demo: {error}")
    st.stop()

manager = ManagerAgent(
    SpecialistAgent("Fundamental", models["fundamental"], FUNDAMENTAL),
    SpecialistAgent("Technical", models["technical"], TECHNICAL),
    SpecialistAgent("Sentiment", models["sentiment"], SENTIMENT),
    SpecialistAgent("Risk", models["risk"], RISK),
    DevilAdvocate(),
)
BASE_FEATURES = FUNDAMENTAL + TECHNICAL + SENTIMENT + ["volatility_20d"]
CLASSIFICATION = results["classification"]
TRADING = results["trading_simulation"]


def hero(title: str, subtitle: str, section: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">◈ &nbsp; {section}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_card(label: str, value: str, foot: str) -> None:
    st.markdown(
        f'<div class="panel"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div><div class="stat-foot">{foot}</div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig: go.Figure, height: int = 310) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "DM Sans, sans-serif", "color": "#aab7c6", "size": 11},
        margin={"l": 8, "r": 8, "t": 22, "b": 8},
        legend={"orientation": "h", "y": 1.12, "x": 0, "font": {"size": 10}},
        xaxis={"gridcolor": "rgba(165,184,204,.08)", "zerolinecolor": "rgba(165,184,204,.12)"},
        yaxis={"gridcolor": "rgba(165,184,204,.08)", "zerolinecolor": "rgba(165,184,204,.12)"},
    )
    return fig


def render_overview() -> None:
    hero(
        "Decisions, made explainable.",
        "A multi-agent research prototype where specialist signals meet a skeptical risk review—built for transparent, inspectable decisions.",
        "Autonomous financial analysis / demo console",
    )
    st.markdown(
        '<div class="notice"><b>SIMULATED DATA</b> &nbsp; Every company and result shown here comes from a generated benchmark. '
        'This is a research demo—not live market data, investment advice, or a profitability claim.</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    diagnostics = results["diagnostics"]
    baseline = CLASSIFICATION["standalone_baseline"]
    multi_agent = CLASSIFICATION["stockmind_multi_agent"]
    date_start = predictions["date"].min().strftime("%b %d, %Y")
    date_end = predictions["date"].max().strftime("%b %d, %Y")
    metrics = st.columns(4)
    with metrics[0]:
        st.metric("HELD-OUT OBSERVATIONS", f"{len(predictions):,}", "chronological test set")
    with metrics[1]:
        st.metric("BASELINE ACCURACY", f"{baseline['accuracy']:.1%}", "standalone logistic regression")
    with metrics[2]:
        st.metric("AGENT CONSENSUS ACCURACY", f"{multi_agent['accuracy']:.1%}", "specialists + challenge rules")
    with metrics[3]:
        st.metric("CHALLENGE RATE", f"{diagnostics['devils_advocate_challenge_rate']:.1%}", "Devil's Advocate reviews")

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown('<div class="panel-title">Signal quality, side by side</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-caption">Performance on the same chronological synthetic holdout</div>', unsafe_allow_html=True)
        labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Standalone baseline", x=labels, y=[baseline[key] for key in keys],
                             marker_color="#79b8ff", marker_line_width=0))
        fig.add_trace(go.Bar(name="StockMind agents", x=labels, y=[multi_agent[key] for key in keys],
                             marker_color="#78f0c0", marker_line_width=0))
        fig.update_layout(barmode="group", yaxis={"range": [0, 1], "tickformat": ".0%"})
        st.plotly_chart(chart_layout(fig), use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown('<div class="panel-title">System pulse</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-caption">An auditable snapshot of the demo pipeline</div>', unsafe_allow_html=True)
        stat_card("EXPLANATION COMPLETENESS", f"{diagnostics['explanation_completeness']:.0%}",
                  "decisions with rationale and evidence")
        stat_card("EVIDENCE ITEMS / DECISION", f"{diagnostics['average_evidence_items_per_decision']:.1f}",
                  "feature evidence from the specialist agents")
        stat_card("TEST WINDOW", f"{date_start} — {date_end}", "chronologically held-out observations")

    st.write("")
    bottom_left, bottom_right = st.columns([1.25, 1], gap="large")
    with bottom_left:
        st.markdown('<div class="panel-title">Synthetic equity path</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-caption">Cumulative return from the held-out simulation; frictionless and illustrative</div>', unsafe_allow_html=True)
        base_positions = predictions.assign(
            base_component=predictions["future_return"] * predictions["baseline_prediction"],
            agent_component=predictions["future_return"] * predictions["stockmind_prediction"],
        ).groupby("date", as_index=False).agg(
            baseline=("base_component", "mean"), agents=("agent_component", "mean")
        )
        fig = go.Figure()
        for label, column, color in [
            ("Standalone baseline", "baseline", "#79b8ff"),
            ("StockMind agents", "agents", "#78f0c0"),
        ]:
            fig.add_trace(go.Scatter(
                x=base_positions["date"], y=(1 + base_positions[column]).cumprod(),
                name=label, mode="lines", line={"color": color, "width": 2},
            ))
        fig.update_layout(yaxis_title="Portfolio value · starting at 1.0")
        st.plotly_chart(chart_layout(fig, 280), use_container_width=True, config={"displayModeBar": False})
    with bottom_right:
        st.markdown('<div class="panel-title">Where the system lands</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-caption">Synthetic benchmark results; context matters</div>', unsafe_allow_html=True)
        st.metric("BASELINE CUMULATIVE RETURN", f"{TRADING['standalone_baseline']['cumulative_return']:.1%}")
        st.metric("AGENT CUMULATIVE RETURN", f"{TRADING['stockmind_multi_agent']['cumulative_return']:.1%}")
        st.caption("No transaction costs, slippage, taxes, execution delay, or real-world market data.")


def render_sandbox() -> None:
    hero(
        "The analyst's desk.",
        "Explore a synthetic company snapshot, adjust its signals, and watch the actual trained specialists debate before the manager decides.",
        "Interactive agent sandbox",
    )
    st.markdown(
        '<div class="notice"><b>SANDBOX MODE</b> &nbsp; Inputs are hypothetical synthetic indicators. '
        'The displayed probabilities are model outputs—not forecasts or financial advice.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    companies = sorted(data["company"].unique().tolist())
    company_col, scenario_col = st.columns([1, 2])
    with company_col:
        company = st.selectbox("Illustrative company", companies, index=2)
    with scenario_col:
        scenario = st.selectbox(
            "Load a starting snapshot",
            ["Latest synthetic observation", "Bullish technicals", "Cautious / high risk", "Balanced signals"],
        )

    company_data = data[data["company"] == company].sort_values("date")
    if scenario == "Latest synthetic observation":
        default_row = company_data.iloc[-1]
    elif scenario == "Bullish technicals":
        default_row = company_data.nlargest(1, "momentum_20d").iloc[0]
    elif scenario == "Cautious / high risk":
        default_row = company_data.nlargest(1, "volatility_20d").iloc[0]
    else:
        default_row = company_data.loc[company_data["momentum_20d"].abs().idxmin()]

    feature_columns = st.columns(4)
    ranges = {
        "revenue_growth": (-0.15, 0.20, 0.001, "Revenue growth"),
        "profit_margin": (-0.08, 0.35, 0.001, "Profit margin"),
        "debt_to_equity": (0.1, 2.0, 0.01, "Debt / equity"),
        "momentum_20d": (-0.10, 0.10, 0.001, "20-day momentum"),
        "sma_ratio": (0.88, 1.12, 0.001, "SMA ratio"),
        "rsi": (5.0, 95.0, 0.5, "RSI"),
        "sentiment_score": (-1.0, 1.0, 0.01, "Sentiment score"),
        "volatility_20d": (0.005, 0.12, 0.001, "20-day volatility"),
    }

    def slider_default(value: float, minimum: float, maximum: float, step: float) -> float:
        decimals = len(str(step).partition(".")[2])
        bounded = float(np.clip(value, minimum, maximum))
        aligned = minimum + round((bounded - minimum) / step) * step
        return float(round(aligned, decimals))

    selection = (company, scenario)
    if st.session_state.get("sandbox_selection") != selection:
        for feature, (minimum, maximum, step, _) in ranges.items():
            st.session_state[f"input_{feature}"] = slider_default(
                default_row[feature], minimum, maximum, step
            )
        st.session_state.pop("sandbox_result", None)
        st.session_state["sandbox_selection"] = selection

    inputs = {}
    with st.form("agent_sandbox_form"):
        for index, (feature, (minimum, maximum, step, label)) in enumerate(ranges.items()):
            with feature_columns[index % 4]:
                st.markdown(f'<div class="stat-label">{label}</div>', unsafe_allow_html=True)
                inputs[feature] = st.slider(
                    label,
                    min_value=float(minimum),
                    max_value=float(maximum),
                    step=float(step),
                    key=f"input_{feature}",
                    label_visibility="collapsed",
                )
        submitted = st.form_submit_button("Run the agent council  →", use_container_width=True)

    if submitted or "sandbox_result" not in st.session_state:
        sample = pd.Series(inputs)
        manager_result = manager.decide(sample, CompanyMemory().retrieve(company))
        baseline_probability = float(models["baseline"].predict_proba(
            pd.DataFrame([[sample[feature] for feature in BASE_FEATURES]], columns=BASE_FEATURES)
        )[0, 1])
        st.session_state["sandbox_result"] = {
            "manager": manager_result,
            "baseline_probability": baseline_probability,
        }

    result = st.session_state["sandbox_result"]
    manager_result = result["manager"]
    decision = manager_result["decision"]
    decision_class = "hold" if decision == "HOLD" else ""
    verdict, overview = st.columns([1, 1.35], gap="large")
    with verdict:
        st.markdown(
            f'<div class="decision {decision_class}"><div class="stat-label">MANAGER DECISION</div>'
            f'<div class="decision-title {decision_class}">{decision} <span style="font-size:16px;color:#aab7c6">'
            f'· {manager_result["probability_up"]:.1%} consensus</span></div>'
            f'<div class="agent-note">Baseline probability: {result["baseline_probability"]:.1%} &nbsp;·&nbsp; '
            f'Risk probability: {manager_result["risk_probability"]:.1%}</div></div>',
            unsafe_allow_html=True,
        )
        if manager_result["challenge"]["challenge"]:
            reasons = "<br>".join(f"• {reason}" for reason in manager_result["challenge"]["reasons"])
            st.markdown(
                f'<div class="notice" style="margin-top:12px"><b>DEVIL\'S ADVOCATE — CHALLENGE RAISED</b><br>{reasons}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="panel" style="margin-top:12px"><span style="color:#78f0c0">✓</span> '
                '<b>Devil\'s Advocate</b><br><span class="agent-note">No blocking challenge was found.</span></div>',
                unsafe_allow_html=True,
            )
        st.caption(manager_result["rationale"])
    with overview:
        st.markdown('<div class="panel-title">Specialist point of view</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-caption">Each probability comes from a trained project model</div>', unsafe_allow_html=True)
        agent_cols = st.columns(3)
        agent_colors = ["#79b8ff", "#78f0c0", "#d4a3ff"]
        for column, opinion, color in zip(agent_cols, manager_result["opinions"], agent_colors):
            with column:
                st.markdown(
                    f'<div class="agent-card"><div class="agent-name">{opinion["agent"].upper()}</div>'
                    f'<div class="agent-value" style="color:{color}">{opinion["probability_up"]:.1%}</div>'
                    f'<div class="agent-note">probability of upward outcome</div></div>',
                    unsafe_allow_html=True,
                )
        fig = go.Figure(go.Bar(
            x=[opinion["probability_up"] for opinion in manager_result["opinions"]],
            y=[opinion["agent"] for opinion in manager_result["opinions"]],
            orientation="h",
            marker_color=agent_colors,
        ))
        fig.update_layout(xaxis={"range": [0, 1], "tickformat": ".0%", "title": "Probability UP"}, yaxis={"autorange": "reversed"})
        st.plotly_chart(chart_layout(fig, 220), use_container_width=True, config={"displayModeBar": False})

    with st.expander("Inspect the evidence behind each agent"):
        for opinion in manager_result["opinions"]:
            st.markdown(f"**{opinion['agent']}** — {opinion['rationale']}")
            evidence = pd.DataFrame(opinion["evidence"]).rename(columns={"feature": "Signal", "value": "Input"})
            st.dataframe(evidence, hide_index=True, use_container_width=True)
    st.caption(
        f"Starting snapshot drawn from {company} synthetic observation on "
        f"{pd.Timestamp(default_row['date']).strftime('%Y-%m-%d')}. "
        "Changing sliders requires selecting “Run the agent council” to refresh the decision."
    )


def render_backtest() -> None:
    hero(
        "Evidence over instinct.",
        "Compare the multi-agent prototype with its standalone model on the same chronological holdout, and inspect where the system agrees or diverges.",
        "Backtest & evaluation",
    )
    st.markdown(
        '<div class="notice"><b>READ THIS FIRST</b> &nbsp; All metrics use synthetic data and a simplified frictionless simulation. '
        'They do not indicate expected real-market returns.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    baseline = CLASSIFICATION["standalone_baseline"]
    agents = CLASSIFICATION["stockmind_multi_agent"]
    cols = st.columns(5)
    for column, label, key in zip(cols, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                  ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        with column:
            st.metric(label, f"{agents[key]:.1%}", f"{agents[key] - baseline[key]:+.1%} vs baseline")

    left, right = st.columns(2, gap="large")
    for column, label, name, color in [
        (left, "Standalone baseline", "standalone_baseline", "#79b8ff"),
        (right, "StockMind multi-agent", "stockmind_multi_agent", "#78f0c0"),
    ]:
        with column:
            st.markdown(f'<div class="panel-title">{label}</div>', unsafe_allow_html=True)
            matrix = np.asarray(results["confusion_matrices"][name])
            fig = go.Figure(go.Heatmap(
                z=matrix, x=["Predicted DOWN", "Predicted UP"], y=["Actual DOWN", "Actual UP"],
                text=matrix, texttemplate="%{text}", colorscale=[[0, "#10212a"], [1, color]],
                showscale=False, hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
            ))
            fig.update_layout(yaxis={"autorange": "reversed"}, xaxis={"side": "bottom"})
            st.plotly_chart(chart_layout(fig, 300), use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div class="panel-title">Trading simulation</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-caption">Frictionless synthetic strategy, equal-weight across companies</div>', unsafe_allow_html=True)
    trading_cols = st.columns(3)
    for column, label, key in zip(trading_cols, ["Cumulative return", "Annualized Sharpe", "Maximum drawdown"],
                                  ["cumulative_return", "annualized_sharpe", "max_drawdown"]):
        with column:
            st.metric(label, f"{TRADING['standalone_baseline'][key]:.2f}" if key == "annualized_sharpe"
                      else f"{TRADING['standalone_baseline'][key]:.1%}",
                      "standalone baseline")
            st.metric(label, f"{TRADING['stockmind_multi_agent'][key]:.2f}" if key == "annualized_sharpe"
                      else f"{TRADING['stockmind_multi_agent'][key]:.1%}",
                      "StockMind multi-agent")
    st.caption("The elevated Sharpe values and near-zero drawdown reflect the synthetic data design and simple return assumptions.")

    st.markdown('<div class="panel-title">Recent synthetic decisions</div>', unsafe_allow_html=True)
    recent = predictions.sort_values("date", ascending=False).head(15).sort_values(["date", "company"], ascending=[False, True])
    display = recent[["date", "company", "decision", "baseline_probability", "stockmind_probability",
                      "risk_probability", "devils_advocate_challenge"]].copy()
    display["date"] = display["date"].dt.strftime("%Y-%m-%d")
    for column in ["baseline_probability", "stockmind_probability", "risk_probability"]:
        display[column] = display[column].map(lambda value: f"{value:.1%}")
    display = display.rename(columns={
        "date": "Date", "company": "Company", "decision": "Agent decision",
        "baseline_probability": "Baseline UP", "stockmind_probability": "Consensus UP",
        "risk_probability": "Risk probability", "devils_advocate_challenge": "Challenge raised",
    })
    st.dataframe(display, hide_index=True, use_container_width=True)


def render_methodology() -> None:
    hero(
        "Five perspectives. One decision.",
        "A guided look at how StockMind turns feature evidence into an auditable decision—and what this prototype does not claim.",
        "System architecture",
    )
    stages = [
        ("01", "FUNDAMENTAL", "Revenue growth, profit margin, and debt-to-equity feed a trained specialist classifier."),
        ("02", "TECHNICAL", "Momentum, simple moving-average ratio, and RSI form the technical specialist's signal set."),
        ("03", "SENTIMENT", "A numeric synthetic sentiment score is used; there is no live news feed or fine-tuned LLM."),
        ("04", "RISK REVIEW", "A separate model estimates risk probability from volatility and debt-to-equity."),
        ("05", "DEVIL'S ADVOCATE", "The reviewer challenges decisions for high risk, wide specialist disagreement, or weak consensus."),
        ("06", "MANAGER + MEMORY", "The manager averages specialist probabilities; company memory keeps prior decisions in sequence."),
    ]
    for number, name, description in stages:
        left, right = st.columns([1, 5])
        with left:
            st.markdown(f'<div class="agent-value">{number}</div>', unsafe_allow_html=True)
        with right:
            st.markdown(f'<div class="panel-title">{name}</div><div class="panel-caption">{description}</div>', unsafe_allow_html=True)
            st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("### What this demo is—and isn't")
    good, limits = st.columns(2, gap="large")
    with good:
        st.markdown(
            '<div class="panel"><div class="panel-title">What it demonstrates</div>'
            '<p>• Multiple specialist models with distinct input features<br>'
            '• Transparent probability aggregation and challenge rules<br>'
            '• A sequential, inspectable evaluation workflow<br>'
            '• Deterministic results on a reproducible synthetic benchmark</p></div>',
            unsafe_allow_html=True,
        )
    with limits:
        st.markdown(
            '<div class="panel"><div class="panel-title">Important limitations</div>'
            '<p>• No real or live market data; companies are illustrative labels<br>'
            '• No actual financial LLM or real news sentiment pipeline<br>'
            '• No transaction costs, slippage, taxes, or execution simulation<br>'
            '• Benchmark performance is not evidence of investment returns</p></div>',
            unsafe_allow_html=True,
        )
    st.markdown("### Held-out classification snapshot")
    classification_snapshot = pd.DataFrame([
        {"Model": "Standalone baseline", **CLASSIFICATION["standalone_baseline"]},
        {"Model": "StockMind multi-agent", **CLASSIFICATION["stockmind_multi_agent"]},
    ])
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        classification_snapshot[metric] = classification_snapshot[metric].map(
            lambda value: f"{value:.1%}"
        )
    st.dataframe(classification_snapshot, hide_index=True, use_container_width=True)


with st.sidebar:
    st.markdown('<div class="sidebar-brand">stock<span>mind</span> ◈</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">AGENTIC RESEARCH TERMINAL</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        ["Briefing room", "Agent sandbox", "Backtest lab", "How it works"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown('<div class="stat-label">SYSTEM STATUS</div>', unsafe_allow_html=True)
    st.markdown("🟢 &nbsp; **Models loaded**", unsafe_allow_html=True)
    st.markdown("🟡 &nbsp; **Synthetic data mode**", unsafe_allow_html=True)
    st.markdown("---")
    st.caption(f"Holdout · {len(predictions):,} rows")
    st.caption("Built for a transparent research demo")

if page == "Briefing room":
    render_overview()
elif page == "Agent sandbox":
    render_sandbox()
elif page == "Backtest lab":
    render_backtest()
else:
    render_methodology()

st.markdown(
    '<div style="text-align:center;color:#657386;font:10px Consolas,monospace;letter-spacing:.08em;margin-top:42px">'
    'STOCKMIND · SYNTHETIC RESEARCH PROTOTYPE · NOT INVESTMENT ADVICE</div>',
    unsafe_allow_html=True,
)
