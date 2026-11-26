from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.ai.dataset import FEATURE_COLUMNS

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_all_dashboard_pages_render_and_acquisition_control_runs():
    app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
    assert not app.exception
    assert [item.value for item in app.title] == ["Project Overview"]
    assert len(app.metric) >= 4
    assert len(app.get("json")) == 0
    data_mode = next(
        widget for widget in app.selectbox if widget.key == "dashboard_data_mode"
    )
    assert data_mode.value == "AUTO"
    assert "SIMULATION FALLBACK" in [
        item.value for item in app.metric if item.label == "Active source"
    ]

    navigation = next(
        widget for widget in app.selectbox if widget.key == "dashboard_navigation"
    )
    pages = list(navigation.options)
    for page in pages:
        navigation = next(
            widget for widget in app.selectbox if widget.key == "dashboard_navigation"
        )
        navigation.select(page).run()
        assert not app.exception, f"{page}: {[error.message for error in app.exception]}"
        assert [item.value for item in app.title] == [page]

        if page == "Deep-Space Link Budget":
            fspl_before = next(item.value for item in app.metric if item.label == "FSPL")
            range_control = next(
                item for item in app.number_input if item.label == "Range (m)"
            )
            range_control.set_value(4.5e11).run()
            fspl_after = next(item.value for item in app.metric if item.label == "FSPL")
            assert fspl_after != fspl_before

        if page == "Signal Acquisition":
            app.button[0].click().run()
            assert not app.exception
            assert len(app.get("plotly_chart")) == 1
            assert len(app.dataframe) == 1


def _dashboard_real_fixture() -> pd.DataFrame:
    rows = []
    for profile in ("real-A", "real-B", "real-C"):
        for label in (0, 1, 0, 1):
            rows.append(
                {
                    "profile_id": profile,
                    "snr_estimate_db": 8.0,
                    "modulation_order": 1 if label == 0 else 2,
                    "doppler_estimate_hz": 10.0,
                    "drift_estimate_hz_s": 0.1,
                    "tracking_confidence": 0.8,
                    "frequency_residual_estimate_hz": 0.2,
                    "prior_ber": 0.02 if label else 0.1,
                    "prior_packet_success": 0.75,
                    "packet_success": label,
                }
            )
    return pd.DataFrame(rows, columns=["profile_id", *FEATURE_COLUMNS, "packet_success"])


def test_dashboard_displays_real_dataset_provenance_in_ml_page(monkeypatch, tmp_path):
    incoming = tmp_path / "data" / "real" / "incoming"
    incoming.mkdir(parents=True)
    _dashboard_real_fixture().to_csv(incoming / "measured_channel.csv", index=False)
    monkeypatch.setenv("DEEPSPACECOMMAI_DATA_ROOT", str(tmp_path))

    app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
    navigation = next(
        widget for widget in app.selectbox if widget.key == "dashboard_navigation"
    )
    navigation.select("AI/ML Evaluation").run()

    assert not app.exception
    assert "REAL DATA → PROCESSED" in [
        item.value for item in app.metric if item.label == "Active source"
    ]
    assert "measured_channel.csv" in [
        item.value for item in app.metric if item.label == "Dataset"
    ]
    next(
        button for button in app.button if button.label == "Evaluate selected dataset"
    ).click().run()
    assert not app.exception
    assert any(item.label == "Held-out packets" for item in app.metric)

    data_mode = next(
        widget for widget in app.selectbox if widget.key == "dashboard_data_mode"
    )
    data_mode.select("SIMULATION ONLY").run()
    assert "SIMULATION DATA" in [
        item.value for item in app.metric if item.label == "Active source"
    ]

    data_mode = next(
        widget for widget in app.selectbox if widget.key == "dashboard_data_mode"
    )
    data_mode.select("AUTO").run()
    assert "REAL DATA → PROCESSED" in [
        item.value for item in app.metric if item.label == "Active source"
    ]
    (incoming / "measured_channel.csv").unlink()
    navigation = next(
        widget for widget in app.selectbox if widget.key == "dashboard_navigation"
    )
    navigation.select("Data Management").run()
    assert "SIMULATION FALLBACK" in [
        item.value for item in app.metric if item.label == "Active source"
    ]


def test_dashboard_invalid_dataset_shows_fallback_reason(monkeypatch, tmp_path):
    incoming = tmp_path / "data" / "real" / "incoming"
    incoming.mkdir(parents=True)
    (incoming / "invalid.csv").write_text("wrong,columns\n1,2\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSPACECOMMAI_DATA_ROOT", str(tmp_path))

    app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
    navigation = next(
        widget for widget in app.selectbox if widget.key == "dashboard_navigation"
    )
    navigation.select("AI/ML Evaluation").run()

    assert not app.exception
    assert "SIMULATION FALLBACK" in [
        item.value for item in app.metric if item.label == "Active source"
    ]
    assert any("invalid.csv" in item.value for item in app.warning)


def test_dashboard_real_only_mode_does_not_fall_back_to_simulation(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("DEEPSPACECOMMAI_DATA_ROOT", str(tmp_path))
    app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
    navigation = next(
        widget for widget in app.selectbox if widget.key == "dashboard_navigation"
    )
    navigation.select("AI/ML Evaluation").run()
    data_mode = next(
        widget for widget in app.selectbox if widget.key == "dashboard_data_mode"
    )
    data_mode.select("REAL DATA ONLY").run()

    assert not app.exception
    assert any("No compatible" in item.value for item in app.error)
    assert "SIMULATION FALLBACK" not in [
        item.value for item in app.metric if item.label == "Active source"
    ]
