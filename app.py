"""Interactive Streamlit dashboard for the deep-space communication simulator."""

import inspect
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.acquisition.detector import acquire_preamble
from src.acquisition.sequences import bipolar_m_sequence
from src.adaptation.simulation import run_adaptive_comparison
from src.ai.dataset import create_simulation_dataset
from src.ai.training import ModelComparison, evaluate_channel_models
from src.channel.link_budget import LinkParameters, calculate_link_budget
from src.metrics.ber_curve import simulate_ber_curve
from src.receiver.pipeline import run_end_to_end
from src.simulation.closed_loop import run_closed_loop_simulation
from src.utils.config import load_simulation_config
from src.utils.data_sources import (
    DATASET_TYPE,
    MODES,
    DataInventory,
    DataSelection,
    data_directories,
    persist_real_derived_frame,
    persist_simulated_frame,
    resolve_data_source,
)
from experiments.run_acquisition import run_sweep as run_acquisition_sweep
from experiments.run_tracking_comparison import run_comparison as run_tracking_comparison
from experiments.run_tracking_scenarios import run_scenarios as run_loop_scenarios

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
DATA_ROOT = Path(os.environ.get("DEEPSPACECOMMAI_DATA_ROOT", str(ROOT)))
data_directories(DATA_ROOT)
PAGES = (
    "Project Overview",
    "Data Management",
    "System Architecture",
    "Deep-Space Link Budget",
    "Channel Simulation",
    "Signal Acquisition",
    "Doppler Estimation",
    "PLL Tracking",
    "Kalman Comparison",
    "AI/ML Evaluation",
    "Adaptive Communication",
    "BER Analysis",
    "Throughput and Reliability",
    "Full System Simulation",
    "Experiment Results",
    "Methodology",
    "Assumptions",
    "Scientific Limitations",
    "Future Scope",
)
PAGE_SUBSYSTEMS = {
    "Project Overview": "overview",
    "System Architecture": "architecture",
    "Deep-Space Link Budget": "link_budget",
    "Channel Simulation": "channel",
    "Signal Acquisition": "acquisition",
    "Doppler Estimation": "tracking",
    "PLL Tracking": "tracking",
    "Kalman Comparison": "tracking",
    "AI/ML Evaluation": "ai_ml",
    "Adaptive Communication": "adaptation",
    "BER Analysis": "ber",
    "Throughput and Reliability": "metrics",
    "Full System Simulation": "full_system",
    "Experiment Results": "experiment_results",
    "Methodology": "documentation",
    "Assumptions": "documentation",
    "Scientific Limitations": "documentation",
    "Future Scope": "documentation",
}

st.set_page_config(
    page_title="Deep Space Communications Lab",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(
    """
    <style>
    :root {
      color-scheme: dark;
      --space-bg: #071321;
      --space-panel: #0e2035;
      --space-panel-raised: #132a43;
      --space-border: #29445f;
      --space-text: #e7f1fc;
      --space-muted: #a9bfd5;
      --space-cyan: #48d8f5;
      --space-blue: #71a7ff;
    }
    html, body, [class*="css"] {
      font-family: Inter, "Segoe UI", system-ui, sans-serif;
    }
    .stApp, [data-testid="stAppViewContainer"] {
      color: var(--space-text);
      background:
        radial-gradient(ellipse at 82% 0%, rgba(32, 93, 143, .20), transparent 38%),
        linear-gradient(155deg, #071321 0%, #0a1829 52%, #0b1c31 100%);
    }
    [data-testid="stHeader"] {
      background: rgba(7, 19, 33, .86);
      border-bottom: 1px solid rgba(41, 68, 95, .55);
    }
    [data-testid="stMainBlockContainer"] {
      max-width: 1440px;
      padding-top: 2rem;
      padding-bottom: 4rem;
    }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #091726 0%, #0b1b2d 100%);
      border-right: 1px solid var(--space-border);
    }
    [data-testid="stSidebar"] * { color: var(--space-text); }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] p {
      color: var(--space-muted);
      line-height: 1.65;
    }
    h1, h2, h3, h4 {
      color: var(--space-text) !important;
      letter-spacing: -.025em;
    }
    h1 { font-weight: 720 !important; }
    a { color: var(--space-cyan) !important; }
    hr { border-color: var(--space-border); }
    [data-testid="stMetric"] {
      min-height: 112px;
      padding: 16px 18px;
      border: 1px solid var(--space-border);
      border-radius: 14px;
      background: linear-gradient(145deg, rgba(19, 42, 67, .92), rgba(13, 31, 51, .94));
      box-shadow: 0 8px 24px rgba(0, 0, 0, .14);
    }
    [data-testid="stMetricLabel"] { color: var(--space-muted) !important; }
    [data-testid="stMetricValue"] { color: var(--space-text) !important; }
    [data-testid="stMetricDelta"] { color: var(--space-cyan) !important; }
    [data-testid="stVerticalBlockBorderWrapper"] {
      border-color: var(--space-border) !important;
      border-radius: 15px !important;
      background: rgba(14, 32, 53, .58);
    }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div,
    input, textarea {
      color: var(--space-text) !important;
      background: #10243a !important;
      border-color: #35536f !important;
      border-radius: 9px !important;
    }
    [data-baseweb="select"] *,
    [data-baseweb="popover"],
    [role="listbox"],
    [role="option"] {
      color: var(--space-text) !important;
      background-color: #10243a !important;
    }
    [role="option"]:hover,
    [aria-selected="true"] { background-color: #183a57 !important; }
    [data-testid="stSlider"] label,
    [data-testid="stCheckbox"] label,
    [data-testid="stRadio"] label { color: var(--space-text) !important; }
    [data-testid="stTabs"] [role="tablist"] {
      gap: .35rem;
      border-bottom: 1px solid var(--space-border);
    }
    [data-testid="stTabs"] [role="tab"] {
      color: var(--space-muted) !important;
      border-radius: 8px 8px 0 0;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
      color: var(--space-cyan) !important;
      border-bottom-color: var(--space-cyan) !important;
    }
    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
      color: var(--space-text);
      border: 1px solid #42627e;
      border-radius: 9px;
      background: #122a42;
      transition: border-color .15s ease, background .15s ease, transform .15s ease;
    }
    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {
      color: #ffffff;
      border-color: var(--space-cyan);
      background: #173751;
      transform: translateY(-1px);
    }
    [data-testid="stAlert"] {
      color: var(--space-text);
      border: 1px solid #31516d;
      border-radius: 12px;
      background: rgba(18, 42, 66, .72);
    }
    [data-testid="stAlert"] p { color: var(--space-text) !important; }
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
      border: 1px solid var(--space-border);
      border-radius: 12px;
      overflow: hidden;
    }
    [data-testid="stCodeBlock"] {
      border: 1px solid var(--space-border);
      border-radius: 12px;
      background: #091827;
    }
    [data-testid="stCodeBlock"] pre,
    [data-testid="stCodeBlock"] code {
      color: #c6e8ff !important;
    }
    [data-testid="stExpander"] {
      border: 1px solid var(--space-border);
      border-radius: 12px;
      background: rgba(14, 32, 53, .55);
    }
    .hero-card {
      padding: clamp(24px, 4vw, 46px);
      margin: .25rem 0 1.5rem;
      border: 1px solid #2c5272;
      border-radius: 22px;
      background:
        radial-gradient(circle at 88% 20%, rgba(72, 216, 245, .17), transparent 26%),
        linear-gradient(130deg, rgba(17, 43, 68, .98), rgba(9, 25, 42, .98));
      box-shadow: 0 18px 48px rgba(0, 0, 0, .22);
    }
    .hero-eyebrow, .section-eyebrow {
      color: var(--space-cyan);
      font-size: .76rem;
      font-weight: 700;
      letter-spacing: .16em;
      text-transform: uppercase;
    }
    .hero-title {
      max-width: 900px;
      margin: .7rem 0 .85rem;
      color: #f0f7ff;
      font-size: clamp(1.9rem, 4vw, 3.15rem);
      font-weight: 760;
      line-height: 1.12;
      letter-spacing: -.04em;
    }
    .hero-copy {
      max-width: 840px;
      margin: 0;
      color: #c1d3e6;
      font-size: 1.03rem;
      line-height: 1.7;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: .55rem;
      margin-top: 1.35rem;
      padding: .48rem .8rem;
      border: 1px solid rgba(72, 216, 245, .38);
      border-radius: 999px;
      color: #c8f6ff;
      background: rgba(20, 107, 130, .2);
      font-size: .82rem;
      font-weight: 650;
    }
    .status-dot {
      width: .5rem;
      height: .5rem;
      border-radius: 50%;
      background: #47e0b0;
      box-shadow: 0 0 12px rgba(71, 224, 176, .7);
    }
    .module-card {
      height: 100%;
      min-height: 132px;
      padding: 18px;
      border: 1px solid var(--space-border);
      border-radius: 14px;
      background: linear-gradient(145deg, rgba(19, 42, 67, .82), rgba(11, 27, 45, .92));
    }
    .module-card h4 { margin: 0 0 .45rem; color: #e9f4ff; font-size: 1rem; }
    .module-card p { margin: 0; color: var(--space-muted); font-size: .9rem; line-height: 1.55; }
    .sidebar-brand {
      margin: .25rem 0 1.15rem;
      padding: 1rem;
      border: 1px solid var(--space-border);
      border-radius: 14px;
      background: linear-gradient(145deg, #102740, #0b1c30);
    }
    .sidebar-brand strong { display: block; color: #eef7ff; font-size: 1rem; }
    .sidebar-brand span { display: block; margin-top: .35rem; color: var(--space-muted); font-size: .78rem; }
    @media (max-width: 800px) {
      [data-testid="stMainBlockContainer"] { padding: 1.2rem 1rem 2rem; }
      [data-testid="stMetric"] { min-height: 96px; padding: 12px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CHART_COLORS = ["#48d8f5", "#78aaff", "#b69aff", "#54dfb4", "#ffbd72"]
MODULE_CARDS = (
    ("Transmitter", "Seeded payloads, packet framing, preamble, BPSK and QPSK."),
    ("Link and channel", "Free-space link budget, thermal noise, Doppler and optional fading."),
    ("Acquisition", "Known-sequence correlation with timing/frequency search and thresholding."),
    ("Synchronization", "Pilot CFO correction plus BPSK/QPSK Costas phase tracking."),
    ("Doppler tracking", "Frequency/drift Kalman filtering and lock/reacquisition metrics."),
    ("Receiver and metrics", "Integrated packet recovery, BER/SER/PER, throughput and outage."),
    ("AI / ML", "Scenario-held-out channel prediction with separate probability calibration."),
    ("Adaptation", "Paired fixed, rule-based and ML modulation policy experiments."),
    ("Closed loop", "Delayed receiver telemetry feeds the next-packet modulation policy."),
)


def style_figure(figure):
    """Apply the shared dark plotting style without changing plotted data."""
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,24,41,0.72)",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#dce9f7", "size": 13},
        colorway=CHART_COLORS,
        margin={"l": 58, "r": 28, "t": 66, "b": 54},
        title={"x": 0.02, "xanchor": "left", "font": {"size": 18, "color": "#edf6ff"}},
        legend={
            "bgcolor": "rgba(10,25,42,.86)",
            "bordercolor": "#29445f",
            "borderwidth": 1,
            "font": {"color": "#dce9f7"},
        },
        hoverlabel={"bgcolor": "#10243a", "bordercolor": "#48d8f5", "font": {"color": "#f0f7ff"}},
    )
    figure.update_xaxes(
        showgrid=True,
        gridcolor="rgba(77,111,143,.24)",
        zerolinecolor="#38536f",
        linecolor="#38536f",
        tickfont={"color": "#b9cde0"},
        title_font={"color": "#dce9f7"},
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor="rgba(77,111,143,.24)",
        zerolinecolor="#38536f",
        linecolor="#38536f",
        tickfont={"color": "#b9cde0"},
        title_font={"color": "#dce9f7"},
    )
    return figure


def render_chart(figure, *, height: int = 420) -> None:
    figure.update_layout(height=height)
    st.plotly_chart(
        style_figure(figure),
        **stretch_width_kwargs(st.plotly_chart),
        config={"displaylogo": False, "responsive": True},
    )


def stretch_width_kwargs(
    component: Callable[..., object],
) -> dict[str, object]:
    """Use Streamlit's current width API, with compatibility for older releases."""
    if "width" in inspect.signature(component).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


def render_markdown_document(filename: str) -> None:
    """Render a local project document without exposing broken file links."""
    document = (DOCS / filename).read_text(encoding="utf-8")
    document = re.sub(
        r"\[([^\]]+)\]\((?!https?://)([^)]+\.md)(?:#[^)]*)?\)",
        r"\1",
        document,
    )
    st.markdown(document)


@st.cache_data(show_spinner=False)
def cached_ber_sweep(seed: int, bit_count: int) -> pd.DataFrame:
    return simulate_ber_curve(bit_count=bit_count, seed=seed)


@st.cache_data(show_spinner=False)
def cached_acquisition_sweep(seed: int, trials: int) -> pd.DataFrame:
    return run_acquisition_sweep(seed=seed, trials_per_snr=trials)


@st.cache_data(show_spinner=False)
def cached_tracking(seed: int, snr_db: float) -> pd.DataFrame:
    return run_tracking_comparison(seed=seed, snr_db=snr_db)


@st.cache_data(show_spinner=False)
def cached_loop_scenarios(seed: int, trials: int) -> pd.DataFrame:
    return run_loop_scenarios(seed=seed, trials=trials)


@st.cache_resource(show_spinner="Generating simulation data and training models...")
def cached_model_comparison():
    dataset = create_simulation_dataset(seed=2028, packets_per_scenario=40)
    comparison = evaluate_channel_models(dataset, seed=2029)
    persist_simulated_frame(
        dataset,
        category="datasets",
        name="channel-quality-simulation",
        root=DATA_ROOT,
        metadata={"seed": 2028, "packets_per_scenario": 40},
    )
    persist_simulated_frame(
        pd.DataFrame(
            [{"model": item.name, **item.metrics} for item in comparison.evaluations]
        ),
        category="experiment_results",
        name="simulated-ml-evaluation",
        root=DATA_ROOT,
        metadata={"dataset_id": "channel-quality-simulation", "seed": 2029},
    )
    return dataset, comparison


def model_comparison_for_selection(
    selection: DataSelection,
) -> tuple[pd.DataFrame, ModelComparison]:
    """Train from the chosen channel dataset without mixing real and simulated rows."""
    if selection.source != "REAL DATA" or selection.data is None:
        return cached_model_comparison()
    cache_key = f"real_model_comparison_{selection.dataset_id}"
    if cache_key not in st.session_state:
        held_out = (sorted(selection.data["profile_id"].unique())[-1],)
        comparison = evaluate_channel_models(
            selection.data,
            seed=2029,
            held_out_profiles=held_out,
        )
        st.session_state[cache_key] = (selection.data, comparison)
    return st.session_state[cache_key]


def persist_simulated_result(
    frame: pd.DataFrame,
    name: str,
    *,
    category: Literal[
        "generated", "datasets", "experiment_results"
    ] = "experiment_results",
    metadata: dict[str, object] | None = None,
) -> Path:
    return persist_simulated_frame(
        frame,
        category=category,
        name=name,
        root=DATA_ROOT,
        metadata=metadata,
    )


def persist_real_ml_metrics(
    selection: DataSelection,
    comparison: ModelComparison,
) -> None:
    metrics = pd.DataFrame(
        [{"model": item.name, **item.metrics} for item in comparison.evaluations]
    )
    persist_real_derived_frame(
        selection,
        metrics,
        name="channel-quality-model-evaluation",
        root=DATA_ROOT,
        metadata={
            "evaluation_protocol": "profile-held-out; separate calibration profile",
            "held_out_profiles": list(comparison.split.test_profiles),
        },
    )


def show_ber_analysis() -> None:
    bit_count = st.sidebar.select_slider(
        "Monte Carlo bits", options=[10_000, 50_000, 100_000], value=50_000
    )
    seed = st.sidebar.number_input("Experiment seed", value=2033, step=1)
    with st.spinner("Simulating BER over Eb/N0..."):
        data = cached_ber_sweep(int(seed), int(bit_count))
    persist_simulated_result(
        data,
        "ber-analysis",
        metadata={"seed": int(seed), "bit_count": int(bit_count)},
    )
    fig = px.line(
        data,
        x="eb_n0_db",
        y="measured_ber",
        color="modulation",
        markers=True,
        log_y=True,
        hover_data=["bit_errors", "bit_count", "theoretical_ber"],
        title="Empirical BER at equal Eb/N0",
    )
    theory = data.drop_duplicates("eb_n0_db")
    fig.add_scatter(
        x=theory.eb_n0_db,
        y=theory.theoretical_ber,
        mode="lines",
        name="Coherent BPSK/QPSK theory",
        line={"dash": "dash", "color": "#e6eef7", "width": 2},
    )
    fig.update_xaxes(title_text="Eb/N0 (dB)")
    fig.update_yaxes(title_text="Bit error rate (probability)")
    fig.update_layout(legend_title_text="Modulation")
    render_chart(fig)
    st.caption(
        "Monte Carlo points with zero observed errors remain zero in the data; "
        "a logarithmic axis cannot display those points."
    )
    st.dataframe(data, height=360, **stretch_width_kwargs(st.dataframe))


def show_link_budget() -> None:
    defaults = load_simulation_config()["link"]
    st.caption("Free-space propagation and isotropic thermal-noise model · SI input units")
    left, right = st.columns(2)
    with left:
        distance = st.number_input(
            "Range (m)", 1e8, 1e13, float(defaults["distance_m"]),
            step=1e9, format="%.3e",
        )
        frequency = st.number_input(
            "Carrier frequency (Hz)", 1e8, 1e11,
            float(defaults["carrier_frequency_hz"]), step=1e8, format="%.3e",
        )
        power = st.number_input(
            "Transmit power (W)", 0.01, 1000.0, float(defaults["transmit_power_w"])
        )
        tx_gain = st.number_input(
            "Transmit antenna gain (dBi)", 0.0, 80.0,
            float(defaults["transmit_gain_dbi"]),
        )
        rx_gain = st.number_input(
            "Receive antenna gain (dBi)", 0.0, 100.0,
            float(defaults["receive_gain_dbi"]),
        )
    with right:
        temperature = st.number_input(
            "System noise temperature (K)", 1.0, 1000.0,
            float(defaults["system_noise_temperature_k"]),
        )
        bandwidth = st.number_input(
            "Noise bandwidth (Hz)", 1.0, 1e9,
            float(defaults["noise_bandwidth_hz"]), format="%.3e",
        )
        data_rate = st.number_input(
            "Information bit rate (bit/s)", 1.0, 1e9,
            float(defaults["data_rate_bps"]), format="%.3e",
        )
        pointing_loss = st.number_input(
            "Pointing loss (dB)", 0.0, 100.0, float(defaults["pointing_loss_db"])
        )
        other_loss = st.number_input(
            "Other losses (dB)", 0.0, 100.0, float(defaults["other_losses_db"])
        )
    parameters = LinkParameters(
        distance,
        frequency,
        power,
        tx_gain,
        rx_gain,
        temperature,
        bandwidth,
        data_rate,
        pointing_loss,
        other_loss,
    )
    result = calculate_link_budget(parameters)
    cards = st.columns(4)
    cards[0].metric("FSPL", f"{result.free_space_path_loss_db:.2f} dB")
    cards[1].metric("Received power", f"{result.received_power_dbw:.2f} dBW")
    cards[2].metric("SNR", f"{result.snr_db:.2f} dB")
    cards[3].metric("Eb/N0", f"{result.eb_n0_db:.2f} dB")
    st.dataframe(
        pd.DataFrame(
            {
                "Quantity": ["Received power", "Thermal noise", "SNR", "Eb/N0"],
                "Value": [
                    f"{result.received_power_w:.6e} W",
                    f"{result.noise_power_w:.6e} W",
                    f"{result.snr_linear:.6e} ({result.snr_db:.2f} dB)",
                    f"{result.eb_n0_linear:.6e} ({result.eb_n0_db:.2f} dB)",
                ],
            }
        ),
        hide_index=True,
        height=225,
        **stretch_width_kwargs(st.dataframe),
    )


def show_channel_simulation() -> None:
    st.caption("Single-packet complex-baseband run. Controls feed directly into the receiver model.")
    columns = st.columns(4)
    eb_n0 = columns[0].slider("Eb/N0 (dB)", -8.0, 24.0, 12.0, 0.5)
    doppler = columns[1].slider("Residual Doppler (Hz)", -35.0, 35.0, 12.0, 0.5)
    modulation = columns[2].selectbox("Modulation", ["BPSK", "QPSK"])
    fading = columns[3].checkbox("Flat Rayleigh fading", value=False)
    seed = int(st.number_input("Packet seed", value=2031, step=1))
    result = run_end_to_end(
        payload_bits=256,
        modulation=modulation,
        eb_n0_db=eb_n0,
        doppler_offset_hz=doppler,
        seed=seed,
        rayleigh_fading=fading,
    )
    persist_simulated_result(
        pd.DataFrame(
            [
                {
                    "acquired": result.acquisition.detected,
                    "frequency_estimate_hz": result.frequency_estimate_hz,
                    "ber": result.ber,
                    "packet_success": result.packet_success,
                    "eb_n0_db": eb_n0,
                    "doppler_offset_hz": doppler,
                    "modulation": modulation,
                    "rayleigh_fading": fading,
                }
            ]
        ),
        "channel-packet",
        category="generated",
        metadata={"seed": seed, "source": "simulation"},
    )
    cards = st.columns(4)
    cards[0].metric("Acquired", "Yes" if result.acquisition.detected else "No")
    cards[1].metric("Frequency estimate", "Unavailable" if result.frequency_estimate_hz is None else f"{result.frequency_estimate_hz:.3f} Hz")
    cards[2].metric("BER", "Unavailable" if result.ber is None else f"{result.ber:.6f}")
    cards[3].metric("Payload", "Recovered" if result.packet_success else "Not recovered")
    st.caption(
        f"Correlation score {result.acquisition.normalized_correlation:.4f}, "
        f"threshold {result.acquisition.threshold:.4f}; start sample "
        f"{result.acquisition.start_sample}."
    )
    if result.tracking is not None:
        track = pd.DataFrame(
            {
                "symbol": np.arange(len(result.tracking.frequency_hz)),
                "Costas frequency (Hz)": result.tracking.frequency_hz,
                "lock": result.tracking.locked.astype(int),
            }
        )
        figure = px.line(
            track,
            x="symbol",
            y="Costas frequency (Hz)",
            title="Residual carrier tracking",
        )
        figure.update_xaxes(title_text="Symbol index")
        figure.update_yaxes(title_text="Residual frequency (Hz)")
        render_chart(figure)


def show_acquisition() -> None:
    seed = int(st.number_input("Acquisition experiment seed", value=2026, step=1))
    trials = int(st.slider("Trials per SNR", 20, 200, 80, 20))
    if st.button("Run acquisition sweep"):
        with st.spinner("Searching preambles across noisy channel trials..."):
            data = cached_acquisition_sweep(seed, trials)
        st.session_state["acquisition_data"] = data
        persist_simulated_result(
            data,
            "acquisition-sweep",
            metadata={"seed": seed, "trials_per_snr": trials},
        )
    data = st.session_state.get("acquisition_data")
    if data is not None:
        fig = px.line(
            data,
            x="snr_db",
            y="detection_probability",
            markers=True,
            title="Acquisition detection probability",
        )
        fig.add_scatter(
            x=data.snr_db,
            y=data.measured_false_alarm_probability,
            mode="lines",
            line={"dash": "dot", "width": 2},
            name="Measured noise-only false alarm",
        )
        fig.update_xaxes(title_text="Signal-to-noise ratio (dB)")
        fig.update_yaxes(title_text="Probability", range=[0, 1])
        fig.update_layout(legend_title_text="Measurement")
        render_chart(fig)
        st.dataframe(data, height=340, **stretch_width_kwargs(st.dataframe))
    else:
        st.info("Run the sweep to generate fresh measurements.")


def show_tracking(page: str) -> None:
    if page == "PLL Tracking":
        seed = int(st.number_input("PLL scenario seed", value=2034, step=1))
        trials = int(st.slider("Trials per scenario and SNR", 2, 20, 8, 2))
        if st.button("Run Costas loop stress test"):
            data = cached_loop_scenarios(seed, trials)
            st.session_state["loop_scenario_data"] = data
            persist_simulated_result(
                data,
                "costas-loop-scenarios",
                metadata={"seed": seed, "trials": trials},
            )
        data = st.session_state.get("loop_scenario_data")
        if data is not None:
            figure = px.line(
                data,
                x="snr_db",
                y="locked_fraction",
                color="scenario",
                markers=True,
                title="Costas lock fraction across dynamic frequency profiles",
            )
            figure.update_xaxes(title_text="Signal-to-noise ratio (dB)")
            figure.update_yaxes(title_text="Fraction of symbols locked", range=[0, 1])
            figure.update_layout(legend_title_text="Frequency profile")
            render_chart(figure)
            st.dataframe(data, height=360, **stretch_width_kwargs(st.dataframe))
        else:
            st.info("Run the stress test to measure lock, loss, and reacquisition.")
        return
    seed = int(st.number_input("Tracking experiment seed", value=2027, step=1))
    snr_db = st.slider("Pilot SNR (dB)", 0.0, 24.0, 12.0, 1.0)
    if st.button("Run PLL/Kalman comparison"):
        data = cached_tracking(seed, snr_db)
        st.session_state["tracking_data"] = data
        persist_simulated_result(
            data,
            "doppler-tracking-comparison",
            metadata={"seed": seed, "snr_db": snr_db},
        )
    data = st.session_state.get("tracking_data")
    if data is not None:
        plot_data = data.melt(
            id_vars=["time_s"],
            value_vars=["ground_truth_hz", "raw_measurement_hz", "pll_hz", "kalman_hz"],
            var_name="Estimator",
            value_name="Frequency (Hz)",
        )
        figure = px.line(
            plot_data,
            x="time_s",
            y="Frequency (Hz)",
            color="Estimator",
            title="Frequency estimates against simulated truth",
        )
        figure.update_xaxes(title_text="Time (s)")
        figure.update_yaxes(title_text="Frequency (Hz)")
        figure.update_layout(legend_title_text="Estimator")
        render_chart(figure)
        errors = []
        for column in ("raw_measurement_hz", "pll_hz", "kalman_hz"):
            errors.append(
                {
                    "Estimator": column,
                    "RMSE (Hz)": float(
                        np.sqrt(np.mean((data[column] - data["ground_truth_hz"]) ** 2))
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(errors),
            hide_index=True,
            **stretch_width_kwargs(st.dataframe),
        )
    else:
        st.info("Run the tracking comparison to generate measurements.")


def show_ml_evaluation(selection: DataSelection) -> None:
    source_key = (selection.source, selection.dataset_id or "simulation-default")
    if st.button("Evaluate selected dataset"):
        with st.spinner("Validating grouped profiles and fitting channel models..."):
            dataset, comparison = model_comparison_for_selection(selection)
            st.session_state["ml_dataset"] = dataset
            st.session_state["ml_comparison"] = comparison
            st.session_state["ml_source_key"] = source_key
            if selection.source == "REAL DATA":
                persist_real_ml_metrics(selection, comparison)
            else:
                persist_simulated_result(
                    pd.DataFrame(
                        [
                            {"model": item.name, **item.metrics}
                            for item in comparison.evaluations
                        ]
                    ),
                    "ml-evaluation",
                    metadata={"seed": 2029, "dataset_source": selection.source},
                )
    if (
        "ml_comparison" not in st.session_state
        or st.session_state.get("ml_source_key") != source_key
    ):
        st.info(
            "Evaluation is on demand. Only the dataset selected above is used; "
            "results from a different source or mode are not reused."
        )
        return
    dataset = st.session_state["ml_dataset"]
    comparison = st.session_state["ml_comparison"]
    metrics = pd.DataFrame(
        [{"Model": item.name, **item.metrics} for item in comparison.evaluations]
    )
    metric_cards = st.columns(4)
    if not metrics.empty:
        best = metrics.loc[metrics["f1"].idxmax()]
        metric_cards[0].metric("Held-out packets", f"{len(comparison.split.test):,}")
        metric_cards[1].metric("Test profiles", len(comparison.split.test_profiles))
        metric_cards[2].metric("Top model", str(best["Model"]))
        metric_cards[3].metric("Top F1", f"{best['f1']:.3f}")
    st.dataframe(
        metrics,
        hide_index=True,
        height=180,
        **stretch_width_kwargs(st.dataframe),
    )
    st.caption(
        f"Train profiles: {len(comparison.split.train_profiles)}; "
        f"unseen test profiles: {len(comparison.split.test_profiles)}; "
        f"train/test rows: {len(comparison.split.train)}/{len(comparison.split.test)}."
    )
    st.subheader("Packet outcome balance")
    class_counts = (
        dataset["packet_success"]
        .value_counts()
        .rename(index={0: "Failure", 1: "Success"})
        .rename_axis("Outcome")
        .reset_index(name="Packets")
    )
    class_figure = px.bar(
        class_counts,
        x="Outcome",
        y="Packets",
        color="Outcome",
        title="Selected dataset class distribution",
    )
    render_chart(class_figure, height=300)
    for item in comparison.evaluations:
        with st.container(border=True):
            st.subheader(item.name)
            confusion = pd.DataFrame(
                item.confusion,
                index=["Actual failure", "Actual success"],
                columns=["Predicted failure", "Predicted success"],
            )
            st.dataframe(
                confusion,
                height=140,
                **stretch_width_kwargs(st.dataframe),
            )
        if item.feature_importance is not None:
            importance = item.feature_importance.sort_values(
                "importance", ascending=True
            )
            figure = px.bar(
                importance,
                x="importance",
                y="feature",
                orientation="h",
                title=f"{item.name} feature importance",
            )
            figure.update_xaxes(title_text="Importance (relative)")
            figure.update_yaxes(title_text="Input feature")
            render_chart(figure, height=360)
    if selection.source == "REAL DATA":
        st.warning(
            "These metrics are derived from the supplied, profile-held-out dataset. "
            "They do not establish deep-space or mission-level validation."
        )
        st.caption(
            f"Input: {selection.dataset_filename} · {selection.provenance}"
        )
    else:
        st.caption("Model training and held-out evaluation use simulator-generated data.")


def run_adaptive_experiment(ml_selection: DataSelection) -> None:
    with st.spinner("Training unseen-profile model and simulating paired strategies..."):
        _, comparison = model_comparison_for_selection(ml_selection)
        forest = next(
            item.model
            for item in comparison.evaluations
            if item.name == "Random forest"
        )
        summary, packets = run_adaptive_comparison(
            forest, seed=2030, packets_per_snr=40, payload_bits=256
        )
        st.session_state["adaptive_summary"] = summary
        st.session_state["adaptive_packets"] = packets
        st.session_state["adaptive_source_key"] = (
            ml_selection.source,
            ml_selection.dataset_id or "simulation-default",
        )
        persist_simulated_result(
            summary,
            "adaptive-strategy-summary",
            metadata={
                "seed": 2030,
                "model_training_source": ml_selection.source,
                "training_dataset": ml_selection.dataset_filename,
                "outcome_source": "simulation",
            },
        )
        persist_simulated_result(
            packets,
            "adaptive-packet-results",
            metadata={
                "seed": 2030,
                "model_training_source": ml_selection.source,
                "training_dataset": ml_selection.dataset_filename,
                "outcome_source": "simulation",
            },
        )


def show_adaptive(ml_selection: DataSelection) -> None:
    st.caption(
        "Paired channel realizations and symbol-rate conditions; QPSK carries "
        "twice the bits per symbol at the corresponding Eb/N0 tradeoff."
    )
    if ml_selection.source == "REAL DATA":
        st.caption(
            f"The ML policy is trained from {ml_selection.dataset_filename}; "
            "all adaptive packet outcomes and comparison metrics remain simulated."
        )
    else:
        st.caption("Model training and adaptive packet outcomes use simulation data.")
    if st.button("Train/evaluate and run paired adaptive comparison"):
        run_adaptive_experiment(ml_selection)
    if "adaptive_summary" not in st.session_state:
        st.info("Run the paired experiment to generate actual comparison metrics.")
        return
    expected_source_key = (
        ml_selection.source,
        ml_selection.dataset_id or "simulation-default",
    )
    if st.session_state.get("adaptive_source_key") != expected_source_key:
        st.info("The displayed comparison was produced from a different data source. Run it again.")
        return
    summary = st.session_state["adaptive_summary"]
    packets = st.session_state["adaptive_packets"]
    best_rate = summary.loc[summary["throughput_bps"].idxmax()]
    best_reliability = summary.loc[summary["reliability"].idxmax()]
    cards = st.columns(4)
    cards[0].metric("Strategies", len(summary))
    cards[1].metric("Packet attempts / strategy", int(summary["successful_packets"].iloc[0] + summary["failed_packets"].iloc[0]))
    cards[2].metric("Highest throughput", str(best_rate["strategy"]), f"{best_rate['throughput_bps']:.1f} bit/s")
    cards[3].metric("Highest reliability", str(best_reliability["strategy"]), f"{best_reliability['reliability']:.3f}")
    table = summary.rename(
        columns={
            "strategy": "Strategy",
            "ber": "BER",
            "per": "PER",
            "throughput_bps": "Throughput (bit/s)",
            "outage_fraction": "Outage fraction",
            "availability": "Availability",
            "reliability": "Reliability",
            "spectral_efficiency_bps_hz": "Spectral efficiency (bit/s/Hz)",
            "successful_packets": "Successful packets",
            "failed_packets": "Failed packets",
            "recovery_time_s": "Recovery time (s)",
            "adaptation_delay_s": "Adaptation delay (s)",
            "modulation_switches": "Modulation switches",
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        height=235,
        **stretch_width_kwargs(st.dataframe),
    )
    rate_figure = px.bar(
        summary,
        x="strategy",
        y="throughput_bps",
        color="strategy",
        title="Delivered payload throughput by strategy",
    )
    rate_figure.update_xaxes(title_text="Transmission strategy")
    rate_figure.update_yaxes(title_text="Throughput (bit/s)")
    rate_figure.update_layout(showlegend=False)
    render_chart(rate_figure, height=350)
    per_data = (
        packets.groupby(["strategy", "snr_es_n0_db"], as_index=False)
        .agg(per=("packet_success", lambda values: 1.0 - values.mean()))
    )
    per_figure = px.line(
        per_data,
        x="snr_es_n0_db",
        y="per",
        color="strategy",
        markers=True,
        title="Packet error rate across common channel conditions",
    )
    per_figure.update_xaxes(title_text="Es/N0 schedule (dB)")
    per_figure.update_yaxes(title_text="Packet error rate", range=[0, 1])
    per_figure.update_layout(legend_title_text="Strategy")
    render_chart(per_figure)


def show_throughput(ml_selection: DataSelection) -> None:
    if ml_selection.source == "REAL DATA":
        st.caption(
            f"Controller training input: {ml_selection.dataset_filename} "
            "(real data). Throughput/reliability outcomes are simulated."
        )
    else:
        st.caption("Model training and throughput/reliability outcomes use simulation data.")
    expected_source_key = (
        ml_selection.source,
        ml_selection.dataset_id or "simulation-default",
    )
    result_is_current = (
        "adaptive_summary" in st.session_state
        and st.session_state.get("adaptive_source_key") == expected_source_key
    )
    if not result_is_current:
        st.info(
            "Run the paired adaptive experiment to populate throughput and reliability "
            "for the current model-training source."
        )
        if st.button("Run paired strategy experiment"):
            run_adaptive_experiment(ml_selection)
    if not (
        "adaptive_summary" in st.session_state
        and st.session_state.get("adaptive_source_key") == expected_source_key
    ):
        return
    summary = st.session_state["adaptive_summary"]
    best_rate = summary.loc[summary["throughput_bps"].idxmax()]
    best_reliability = summary.loc[summary["reliability"].idxmax()]
    cards = st.columns(4)
    cards[0].metric("Strategies compared", len(summary))
    cards[1].metric("Highest throughput", f"{best_rate['throughput_bps']:.1f} bit/s", str(best_rate["strategy"]))
    cards[2].metric("Highest reliability", f"{best_reliability['reliability']:.3f}", str(best_reliability["strategy"]))
    cards[3].metric("Max spectral efficiency", f"{summary['spectral_efficiency_bps_hz'].max():.3f} bit/s/Hz")
    throughput = px.bar(
        summary,
        x="strategy",
        y="throughput_bps",
        color="strategy",
        title="Measured delivered throughput",
    )
    throughput.update_xaxes(title_text="Transmission strategy")
    throughput.update_yaxes(title_text="Throughput (bit/s)")
    throughput.update_layout(showlegend=False)
    render_chart(throughput, height=350)
    reliability = px.bar(
        summary,
        x="strategy",
        y="reliability",
        color="strategy",
        title="Measured packet reliability",
    )
    reliability.update_xaxes(title_text="Transmission strategy")
    reliability.update_yaxes(title_text="Reliability (successful packets / attempts)", range=[0, 1])
    reliability.update_layout(showlegend=False)
    render_chart(reliability, height=350)


def show_full_system(ml_selection: DataSelection) -> None:
    st.caption("Run either one packet through the integrated receiver or a delayed-feedback sequence.")
    if ml_selection.source == "REAL DATA":
        st.caption(
            f"Closed-loop ML training input: {ml_selection.dataset_filename} "
            "(real data); end-to-end packet and feedback outcomes are simulation data."
        )
    else:
        st.caption("End-to-end packet and feedback outcomes use simulation data.")
    if st.button("Run one end-to-end packet"):
        result = run_end_to_end(
            payload_bits=256,
            modulation="BPSK",
            eb_n0_db=12.0,
            doppler_offset_hz=12.0,
            seed=2031,
        )
        st.session_state["full_system_result"] = result
        persist_simulated_result(
            pd.DataFrame(
                [
                    {
                        "acquired": result.acquisition.detected,
                        "frequency_estimate_hz": result.frequency_estimate_hz,
                        "ber": result.ber,
                        "packet_success": result.packet_success,
                    }
                ]
            ),
            "full-system-packet",
            category="generated",
            metadata={"seed": 2031, "source": "simulation"},
        )
    if "full_system_result" in st.session_state:
        result = st.session_state["full_system_result"]
        cards = st.columns(4)
        cards[0].metric("Acquisition", "Acquired" if result.acquisition.detected else "Not acquired")
        cards[1].metric(
            "Estimated residual CFO",
            "Unavailable" if result.frequency_estimate_hz is None else f"{result.frequency_estimate_hz:.3f} Hz",
        )
        cards[2].metric("Payload BER", "Unavailable" if result.ber is None else f"{result.ber:.6f}")
        cards[3].metric("Packet", "Recovered" if result.packet_success else "Not recovered")
        if result.kalman_frequency_hz is not None:
            tracking = pd.DataFrame(
                {
                    "Sample": np.arange(len(result.kalman_frequency_hz)),
                    "Frequency (Hz)": result.kalman_frequency_hz,
                }
            )
            figure = px.line(
                tracking,
                x="Sample",
                y="Frequency (Hz)",
                title="Kalman residual and coarse frequency estimate",
            )
            figure.update_xaxes(title_text="Symbol index")
            figure.update_yaxes(title_text="Frequency (Hz)")
            render_chart(figure, height=340)
    if st.button("Run closed-loop feedback simulation"):
        with st.spinner("Training channel model and simulating delayed feedback..."):
            _, comparison = model_comparison_for_selection(ml_selection)
            forest = next(
                item.model
                for item in comparison.evaluations
                if item.name == "Random forest"
            )
            closed_loop = run_closed_loop_simulation(
                forest, policy="ml", packets_per_level=3, payload_bits=64
            )
            st.session_state["closed_loop_data"] = closed_loop
            st.session_state["closed_loop_source_key"] = (
                ml_selection.source,
                ml_selection.dataset_id or "simulation-default",
            )
            persist_simulated_result(
                closed_loop,
                "closed-loop-feedback",
                metadata={
                    "model_training_source": ml_selection.source,
                    "training_dataset": ml_selection.dataset_filename,
                    "outcome_source": "simulation",
                },
            )
    expected_source_key = (
        ml_selection.source,
        ml_selection.dataset_id or "simulation-default",
    )
    if (
        "closed_loop_data" in st.session_state
        and st.session_state.get("closed_loop_source_key") == expected_source_key
    ):
        st.subheader("Delayed-feedback packet log")
        if ml_selection.source == "REAL DATA":
            st.caption(
                f"ML policy training data: {ml_selection.dataset_filename}; "
                "packet telemetry and outcomes below are simulation results."
            )
        st.dataframe(
            st.session_state["closed_loop_data"],
            height=360,
            **stretch_width_kwargs(st.dataframe),
        )
    elif "closed_loop_data" in st.session_state:
        st.info("The displayed feedback run used a different training source. Run it again.")


def render_data_source_status(selection: DataSelection) -> None:
    dataset_label = selection.dataset_filename
    if dataset_label is None:
        dataset_label = (
            "Unavailable"
            if selection.source == "UNAVAILABLE"
            else "Generated by simulator"
        )
    with st.container(border=True):
        st.markdown("#### Data provenance")
        cards = st.columns(4)
        cards[0].metric("Active source", selection.display_label)
        cards[1].metric("Selected mode", selection.mode)
        cards[2].metric("Dataset", dataset_label)
        cards[3].metric("Validation", selection.validation_status)
        st.caption(
            f"Dataset type: {selection.dataset_type} · "
            f"Subsystem: {selection.subsystem}"
        )
        st.caption(f"Provenance: {selection.provenance}")
        if selection.display_label == "SIMULATION FALLBACK" and selection.fallback_reason:
            st.warning(f"Simulation fallback: {selection.fallback_reason}")
        elif selection.fallback_reason:
            st.caption(f"Selection note: {selection.fallback_reason}")
        if selection.error:
            st.error(selection.error)


def show_data_management(
    selection: DataSelection,
    inventory: DataInventory,
) -> None:
    st.caption(
        "Real input files are read-only. Only validated channel-quality datasets "
        "are currently compatible with the supervised AI/ML evaluation adapter."
    )
    st.caption(f"Supported table type: `{DATASET_TYPE}`.")
    counts = st.columns(4)
    counts[0].metric("Files found", inventory.found_count)
    counts[1].metric("Compatible", inventory.compatible_count)
    counts[2].metric("Invalid", inventory.invalid_count)
    counts[3].metric("Unsupported", inventory.unsupported_count)
    st.subheader("Current selection")
    st.markdown(f"**Mode:** {selection.mode}  ·  **Source:** {selection.display_label}")
    st.markdown(f"**Dataset:** {selection.dataset_filename or 'None'}")
    st.markdown(f"**Validation:** {selection.validation_status}")
    st.markdown(f"**Provenance:** {selection.provenance}")
    if selection.fallback_reason:
        st.warning(f"Fallback reason: {selection.fallback_reason}")
    if selection.error:
        st.error(selection.error)

    st.subheader("Incoming real-data inventory")
    if inventory.records:
        table = pd.DataFrame(
            [
                {
                    "Filename": record.filename,
                    "Format": record.format,
                    "Status": record.status.upper(),
                    "Compatible subsystems": ", ".join(
                        record.compatible_subsystems
                    ) or "None",
                    "Validation": record.validation_status,
                    "Details": record.reason,
                    "Size (bytes)": record.size_bytes,
                    "Last modified (UTC)": record.modified_at,
                    "Source": str(record.metadata.get("source", "Not supplied")),
                    "Collected at": str(record.metadata.get("collected_at", "Not supplied")),
                    "Description": str(record.metadata.get("description", "Not supplied")),
                    "Units": str(record.metadata.get("units", "Column-name units")),
                }
                for record in inventory.records
            ]
        )
        st.dataframe(
            table,
            hide_index=True,
            height=320,
            **stretch_width_kwargs(st.dataframe),
        )
    else:
        st.info("No files are present in data/real/incoming.")
    st.markdown(
        "Place a CSV or JSON channel-quality dataset in "
        "`data/real/incoming/`, then rerun the app or refresh this page. "
        "The original file is never edited."
    )
    st.caption(
        "Real-data use is limited to training/evaluating the channel-quality "
        "models. Other calculations remain simulator outputs. Source and "
        "collection metadata are user-supplied and are not independently verified."
    )


def show_project_overview(
    selection: DataSelection,
    inventory: DataInventory,
) -> None:
    config = load_simulation_config()
    link_budget = calculate_link_budget(LinkParameters(**config["link"]))
    preamble_length = len(
        bipolar_m_sequence(int(config["preamble"]["m_sequence_order"]))
    )
    st.markdown(
        """
        <section class="hero-card">
          <div class="hero-eyebrow">Mission systems · digital communications</div>
          <div class="hero-title">AI-Enabled Deep-Space Communication System</div>
          <p class="hero-copy">
            A modular, reproducible simulator for packet transmission, signal
            acquisition, residual Doppler tracking, channel prediction and
            adaptive communication.
          </p>
          <div class="status-pill"><span class="status-dot"></span>
            Simulation interface ready · no RF hardware
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("System snapshot")
    metrics = st.columns(4)
    metrics[0].metric("Operating mode", selection.mode)
    metrics[1].metric("Configured Eb/N0", f"{link_budget.eb_n0_db:.2f} dB")
    metrics[2].metric(
        "Carrier frequency",
        f"{config['link']['carrier_frequency_hz'] / 1e9:.2f} GHz",
    )
    metrics[3].metric(
        "Preamble",
        f"{preamble_length} chips",
        f"Order {config['preamble']['m_sequence_order']} m-sequence",
    )
    st.subheader("Implemented engineering modules")
    for start in range(0, len(MODULE_CARDS), 3):
        columns = st.columns(3)
        for column, (name, description) in zip(
            columns, MODULE_CARDS[start : start + 3]
        ):
            with column:
                st.markdown(
                    f'<div class="module-card"><h4>{name}</h4>'
                    f"<p>{description}</p></div>",
                    unsafe_allow_html=True,
                )
    with st.container(border=True):
        left, right = st.columns([1.3, 1])
        with left:
            st.markdown("#### Simulation scope")
            st.markdown(
                "Unit-energy BPSK/QPSK packets are processed through link-budget "
                "noise, optional packet-level fading, acquisition, synchronization, "
                "tracking and receiver metrics. Seeded experiments support "
                "repeatable comparisons."
            )
        with right:
            st.markdown("#### Configured link reference")
            st.metric(
                "Free-space path loss",
                f"{link_budget.free_space_path_loss_db:.2f} dB",
            )
            st.metric("Received power", f"{link_budget.received_power_dbw:.2f} dBW")
    data_summary = st.columns(4)
    data_summary[0].metric("Active data source", selection.display_label)
    data_summary[1].metric("Real files discovered", inventory.found_count)
    data_summary[2].metric("Compatible real datasets", inventory.compatible_count)
    data_summary[3].metric("Real-data adapter", "AI/ML channel quality")
    st.caption(
        "This overview's link metrics and preamble settings are calculated from "
        "the project simulation configuration; a real ML dataset does not turn "
        "those calculations into real-world measurements."
    )
    st.info(
        "Educational simulation only. It is not a flight-qualified link and does "
        "not model an RF transmitter, coding, pulse shaping or symbol-timing recovery."
    )


def show_system_architecture() -> None:
    st.caption("PACKET DATA PATH · DELAYED ADAPTATION FEEDBACK")
    stages = (
        ("01 · Transmit", "Seeded payload bits, packet framing and known preamble."),
        ("02 · Modulate", "Unit-energy BPSK or Gray-coded QPSK symbols."),
        ("03 · Propagate", "Link-budget noise, residual Doppler and optional fading."),
        ("04 · Acquire", "Normalized preamble correlation over timing/frequency."),
        ("05 · Synchronize", "Pilot CFO correction, phase resolution and Costas tracking."),
        ("06 · Receive", "Kalman frequency/drift estimate, demodulation and packet metrics."),
        ("07 · Adapt", "Profile-trained channel prediction or rule-based policy."),
        ("08 · Feedback", "Previous packet telemetry selects the next packet mode."),
    )
    for start in range(0, len(stages), 4):
        columns = st.columns(4)
        for column, (label, description) in zip(columns, stages[start : start + 4]):
            with column:
                st.markdown(
                    f'<div class="module-card"><h4>{label}</h4>'
                    f"<p>{description}</p></div>",
                    unsafe_allow_html=True,
                )
    st.markdown("#### Subsystem implementation")
    st.markdown(
        "- `src/transmitter/` builds packets and modulation symbols.\n"
        "- `src/channel/` derives the link and applies baseband impairments.\n"
        "- `src/acquisition/`, `src/synchronization/` and `src/tracking/` "
        "recover packet timing and carrier state.\n"
        "- `src/receiver/` connects these blocks; `src/metrics/` measures "
        "communication performance.\n"
        "- `src/ai/`, `src/adaptation/` and `src/simulation/` implement "
        "held-out prediction, policy comparison and delayed feedback."
    )
    st.caption(
        "The receiver estimates residual baseband frequency; it does not "
        "synthesize the absolute spacecraft carrier."
    )


def show_experiment_results() -> None:
    simulated_results = data_directories(DATA_ROOT)["experiment_results"]
    artifacts = [
        ("Existing results/ (simulation)", path)
        for path in RESULTS.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".csv", ".png", ".jpg", ".jpeg"}
    ]
    artifacts.extend(
        (
            f"data/simulated/experiment_results/{path.relative_to(simulated_results).as_posix()}",
            path,
        )
        for path in simulated_results.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".csv", ".png", ".jpg", ".jpeg"}
    )
    artifacts.sort(key=lambda item: item[0].lower())
    if not artifacts:
        st.info("No experiment artifacts have been generated yet.")
        return
    counts = st.columns(3)
    counts[0].metric("Available artifacts", len(artifacts))
    counts[1].metric(
        "CSV tables", sum(path.suffix.lower() == ".csv" for _, path in artifacts)
    )
    counts[2].metric(
        "Plots",
        sum(
            path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            for _, path in artifacts
        ),
    )
    st.caption(
        "Existing results/ artifacts are preserved and shown as legacy simulation "
        "outputs. New experiments are written under data/simulated/experiment_results/."
    )
    selected_name = st.selectbox(
        "Select a generated result",
        [name for name, _ in artifacts],
        key="result_artifact",
    )
    selected_path = dict(artifacts)[selected_name]
    with st.container(border=True):
        st.markdown(f"#### {selected_path.name}")
        st.caption(f"SIMULATION DATA · {selected_name}")
        if selected_path.suffix.lower() == ".csv":
            preview_rows = st.slider(
                "Preview rows",
                min_value=50,
                max_value=1000,
                value=250,
                step=50,
                key="result_preview_rows",
            )
            frame = pd.read_csv(selected_path, nrows=preview_rows)
            st.caption(
                f"Showing up to {len(frame):,} rows. Download the CSV for the complete result."
            )
            st.dataframe(frame, height=420, **stretch_width_kwargs(st.dataframe))
            st.download_button(
                "Download complete CSV",
                data=selected_path.read_bytes(),
                file_name=selected_path.name,
                mime="text/csv",
            )
        else:
            st.image(
                str(selected_path),
                **stretch_width_kwargs(st.image),
            )


def show_reference_document(page: str) -> None:
    document_map = {
        "Methodology": "methodology.md",
        "Assumptions": "assumptions.md",
        "Scientific Limitations": "limitations.md",
    }
    if page == "Future Scope":
        source = (DOCS / "limitations.md").read_text(encoding="utf-8")
        future_work = source.split("## Future work", maxsplit=1)
        st.caption("Planned engineering extensions from docs/limitations.md")
        st.markdown(future_work[-1].strip() if len(future_work) == 2 else source)
        return
    filename = document_map[page]
    st.caption(f"Project reference · docs/{filename}")
    render_markdown_document(filename)


def render_page(page: str) -> None:
    mode = st.session_state.get("dashboard_data_mode", "AUTO")
    if page == "Data Management":
        selection, inventory = resolve_data_source(mode, "ai_ml", DATA_ROOT)
    else:
        selection, inventory = resolve_data_source(
            mode, PAGE_SUBSYSTEMS[page], DATA_ROOT
        )
    st.caption(
        f"DEEP SPACE COMMUNICATIONS LAB  |  {selection.display_label}"
    )
    st.title(page)
    render_data_source_status(selection)
    if page == "Data Management":
        show_data_management(selection, inventory)
        return
    if selection.error:
        return
    if page == "Project Overview":
        show_project_overview(selection, inventory)
    elif page == "System Architecture":
        show_system_architecture()
    elif page == "Deep-Space Link Budget":
        show_link_budget()
    elif page == "Channel Simulation":
        show_channel_simulation()
    elif page == "Signal Acquisition":
        show_acquisition()
    elif page in ("Doppler Estimation", "PLL Tracking", "Kalman Comparison"):
        show_tracking(page)
    elif page == "AI/ML Evaluation":
        show_ml_evaluation(selection)
    elif page == "Adaptive Communication":
        ml_selection, _ = resolve_data_source(mode, "ai_ml", DATA_ROOT)
        show_adaptive(ml_selection)
    elif page == "BER Analysis":
        show_ber_analysis()
    elif page == "Throughput and Reliability":
        ml_selection, _ = resolve_data_source(mode, "ai_ml", DATA_ROOT)
        show_throughput(ml_selection)
    elif page == "Full System Simulation":
        ml_selection, _ = resolve_data_source(mode, "ai_ml", DATA_ROOT)
        show_full_system(ml_selection)
    elif page == "Experiment Results":
        show_experiment_results()
    elif page == "Methodology":
        show_reference_document(page)
    elif page == "Assumptions":
        show_reference_document(page)
    elif page == "Scientific Limitations":
        show_reference_document(page)
    elif page == "Future Scope":
        show_reference_document(page)


with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <strong>DEEP SPACE / COMMS LAB</strong>
          <span>Research simulator - Python 3.12+</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selection = st.selectbox(
        "Navigate to a subsystem",
        PAGES,
        index=0,
        key="dashboard_navigation",
    )
    st.divider()
    st.selectbox(
        "Data source mode",
        MODES,
        index=0,
        key="dashboard_data_mode",
        help=(
            "AUTO prefers a validated real channel-quality dataset for AI/ML; "
            "other subsystems report their simulation fallback."
        ),
    )
    st.caption("AUTO prefers compatible real data; otherwise it uses simulation.")
    st.caption("Seeded experiments - no RF transmission")
render_page(selection)
