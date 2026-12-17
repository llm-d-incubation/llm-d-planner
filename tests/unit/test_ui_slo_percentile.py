"""The SLO percentile chosen in the UI is the one sent to the recommendation API."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.unit

_UI_DIR = str(Path(__file__).resolve().parents[2] / "ui")


def _slo_targets_app():
    import streamlit as st
    from components.slo import _render_slo_targets
    from state import init_session_state

    init_session_state()
    _render_slo_targets(
        {
            "ttft_ms": {"min": 100, "max": 1000, "default": 500},
            "itl_ms": {"min": 10, "max": 100, "default": 50},
            "e2e_ms": {"min": 1000, "max": 10000, "default": 5000},
        }
    )
    st.text(st.session_state.slo_percentile)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.syspath_prepend(_UI_DIR)
    for name in ("components", "components.slo", "state", "api_client"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return AppTest.from_function(_slo_targets_app).run()


def test_one_selector_offers_only_percentiles_the_api_accepts(app):
    assert not app.exception
    assert len(app.selectbox) == 1
    # The specification schema takes p90, p95 or p99; there is no P50 column to compare against.
    assert app.selectbox[0].options == ["P90", "P95", "P99"]
    assert app.selectbox[0].value == "p95"
    assert app.text[0].value == "p95"


@pytest.mark.parametrize("choice", ["p90", "p99"])
def test_selected_percentile_is_the_one_recommendations_use(app, choice):
    app.selectbox[0].select(choice).run()

    assert not app.exception
    assert app.session_state.slo_percentile == choice
    assert app.text[0].value == choice


def test_selector_follows_a_percentile_set_by_a_generated_specification(app):
    # Specification generation writes slo_percentile directly; the selector must show it and
    # must not write its own stale value back over it.
    app.session_state.slo_percentile = "p99"
    app.run()

    assert not app.exception
    assert app.selectbox[0].value == "p99"
    assert app.session_state.slo_percentile == "p99"

    app.selectbox[0].select("p90").run()
    assert app.session_state.slo_percentile == "p90"
