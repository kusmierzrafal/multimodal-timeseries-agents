"""Smoke tests for the Streamlit application entry point."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from results import compatible_experiments, list_experiments, modality_complementarity
from tsrbench import missing_task_files


def _percent(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.1f}"


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_runs_and_shows_research_overview() -> None:
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=60)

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
    tab_labels = [tab.label for tab in app.tabs]
    assert "Experiments" in tab_labels
    assert "Results" in tab_labels
    selectbox_labels = [item.label for item in app.selectbox]
    assert "Experiment purpose" not in selectbox_labels
    assert "Result purpose" not in selectbox_labels
    assert "Development" not in selectbox_labels
    assert "Evaluation" not in selectbox_labels
    assert "Incomplete experiment" not in selectbox_labels
    button_labels = [item.label for item in app.button]
    assert "Resume experiment" not in button_labels
    markdown = " ".join(item.value for item in app.markdown)
    writes = " ".join(str(item.value) for item in app.text)
    combined = markdown + " " + writes
    assert "Estimated expenditure: unavailable before execution." not in combined
    subheaders = [item.value for item in app.subheader]
    assert "Modality complementarity" in subheaders


@pytest.mark.skipif(bool(missing_task_files()), reason="TSRBench dataset is not available")
def test_app_shows_dataset_dependent_controls() -> None:
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=60)
    assert not app.exception
    checkbox_labels = [item.label for item in app.checkbox]
    assert "Reuse existing results" in checkbox_labels
    number_labels = [item.label for item in app.number_input]
    assert "Parallel requests" in number_labels


@pytest.mark.skipif(bool(missing_task_files()), reason="TSRBench dataset is not available")
def test_results_tab_reports_historical_complementarity() -> None:
    experiments = [
        item
        for item in list_experiments()
        if item["config"].get("model") == "gpt-6-luna"
        and item["config"].get("configuration") in {"numerical", "visual", "multimodal"}
    ]
    configurations = {item["config"].get("configuration") for item in experiments}
    if not {"numerical", "visual", "multimodal"} <= configurations:
        pytest.skip("Historical GPT-6 Luna baseline experiments are not available")

    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=60)
    assert not app.exception
    writes = " ".join(str(item.value) for item in app.text)
    markdown = " ".join(item.value for item in app.markdown)
    combined = markdown + " " + writes
    assert (
        "Oracle accuracy is the proportion of observations answered "
        "correctly by at least one of the Numerical and Visual configurations."
    ) in combined
    overall = next(
        frame.value for frame in app.dataframe if "Oracle (%)" in list(frame.value.columns)
    )
    expected = modality_complementarity(compatible_experiments(list_experiments()))["overall_rows"][
        0
    ]
    assert list(overall["Model"]) == [expected["Model"]]
    assert list(overall["Common observations"]) == [expected["Common observations"]]
    assert list(overall["Numerical (%)"]) == [_percent(expected["Numerical (%)"])]
    assert list(overall["Visual (%)"]) == [_percent(expected["Visual (%)"])]
    assert list(overall["Oracle (%)"]) == [_percent(expected["Oracle (%)"])]
    assert list(overall["Multimodal (%)"]) == [_percent(expected["Multimodal (%)"])]
    assert list(overall["Oracle gap (pp)"]) == [_percent(expected["Oracle gap (pp)"])]
