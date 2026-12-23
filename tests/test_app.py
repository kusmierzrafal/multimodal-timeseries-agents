"""Smoke tests for the Streamlit application entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_runs_and_shows_research_overview() -> None:
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=10)

    assert not app.exception
    assert app.title[0].value == "Multimodal Time Series Agents"

    assert len(app.table) == 1
    overview = app.table[0].value
    assert list(overview.columns) == [
        "Configuration",
        "Input representation",
        "Model calls",
    ]
    assert list(overview["Configuration"]) == [
        "Numerical",
        "Visual",
        "Multimodal",
        "Iterative Multimodal",
        "Multi-Agent",
    ]
