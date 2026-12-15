"""Streamlit smoke tests for the P_215 dashboard (acceptance check #2)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "src" / "dashboard.py")


def _fresh_app():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_all_views_render():
    at = _fresh_app()
    assert not at.exception
    for view in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(view).run()
        assert not at.exception, view


def test_no_trace_selected_does_not_crash():
    at = _fresh_app()
    at.checkbox[0].uncheck()
    at.checkbox[1].uncheck()
    at.run()
    assert not at.exception


def test_scrub_to_minimum_and_last_engine():
    at = _fresh_app()
    at.sidebar.slider[0].set_value(30).run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value(100).run()
    assert not at.exception


def test_individual_sensor_view_honours_raw_toggle():
    at = _fresh_app()
    # Second option of the perspective selectbox: "Individual Sensor Focus"
    at.selectbox[0].set_value("Individual Sensor Focus").run()
    at.checkbox[0].uncheck()  # smoothing off
    at.checkbox[1].uncheck()  # raw off
    at.run()
    assert not at.exception
    assert any("Select at least one trace" in info.value for info in at.info)
