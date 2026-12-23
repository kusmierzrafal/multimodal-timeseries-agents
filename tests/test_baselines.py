"""Tests for Numerical, Visual, and Multimodal baseline input preparation."""

from pathlib import Path

import pytest

from generate_charts import persist_observation_chart
from tsrbench import (
    chart_path_for_task,
    load_chart_jpeg,
    load_task,
    prepare_multimodal_input,
    prepare_numerical_input,
    prepare_visual_input,
)


def _univariate_record(**overrides) -> dict:
    record = {
        "question": "Estimate the value from the series.",
        "domain": "Seismology",
        "timeseries": [[0.123, 1.0, -2.5, 3.14159, 4.0, 5.5, 6.25, 7.0]],
        "choices": ["1.0", "2.0", "3.0", "4.0"],
        "answer": "B",
        "ground_truth_value": "2.0",
        "type": "Reasoning",
    }
    record.update(overrides)
    return record


def test_numerical_contains_complete_numerical_sequences_without_subsampling() -> None:
    record = _univariate_record()
    prepared = prepare_numerical_input(record, "numerical_reasoning")
    prompt = prepared["prompt"]

    assert "0.12,1.00,-2.50,3.14,4.00,5.50,6.25,7.00" in prompt
    assert prompt.count(",") == 7
    assert "Series 1" in prompt
    assert "A. 1.0" in prompt
    assert "B. 2.0" in prompt


def test_numerical_contains_no_image() -> None:
    prepared = prepare_numerical_input(_univariate_record(), "numerical_reasoning")

    assert prepared["image_jpeg"] is None
    assert prepared["messages"][0]["content"] == [{"type": "text", "text": prepared["prompt"]}]
    assert "image_url" not in str(prepared["messages"])


def test_visual_contains_persisted_image_and_no_serialized_series(tmp_path: Path) -> None:
    record = _univariate_record(name_of_series=["Signal"])
    persist_observation_chart(record, "numerical_reasoning", 0, tmp_path)
    image_jpeg = load_chart_jpeg(chart_path_for_task("numerical_reasoning", 0, tmp_path))
    prepared = prepare_visual_input(
        record, "numerical_reasoning", image_jpeg=image_jpeg, generate_chart=False
    )

    assert prepared["image_jpeg"] == image_jpeg
    assert "The time series in the image correspond to: Signal." in prepared["prompt"]
    assert "0.12, 1.00, -2.50, 3.14" not in prepared["prompt"]
    assert "0.12,1.00,-2.50,3.14" not in prepared["prompt"]
    assert "A. 1.0" in prepared["prompt"]
    assert prepared["messages"][0]["content"][1]["type"] == "image_url"


def test_multimodal_preserves_existing_multimodal_behavior() -> None:
    record = _univariate_record(name_of_series=["Signal"])
    prepared = prepare_multimodal_input(record, "numerical_reasoning")

    assert prepared["prompt"].startswith(
        "You are provided with time series data in BOTH text format and visual format (image)."
    )
    assert "Signal: [0.12, 1.00, -2.50, 3.14, 4.00, 5.50, 6.25, 7.00]" in prepared["prompt"]
    assert prepared["image_jpeg"].startswith(b"\xff\xd8")


def test_visual_and_multimodal_reuse_identical_jpeg_bytes(tmp_path: Path) -> None:
    record = _univariate_record(name_of_series=["Signal"])
    persist_observation_chart(record, "numerical_reasoning", 0, tmp_path)
    image_jpeg = load_chart_jpeg(chart_path_for_task("numerical_reasoning", 0, tmp_path))

    prepared_visual = prepare_visual_input(
        record, "numerical_reasoning", image_jpeg=image_jpeg, generate_chart=False
    )
    prepared_multimodal = prepare_multimodal_input(
        record, "numerical_reasoning", image_jpeg=image_jpeg, generate_chart=False
    )

    assert prepared_visual["image_jpeg"] == image_jpeg
    assert prepared_multimodal["image_jpeg"] == image_jpeg
    assert prepared_visual["image_jpeg"] == prepared_multimodal["image_jpeg"]


def test_ground_truth_changes_do_not_affect_baseline_inputs() -> None:
    original = _univariate_record(name_of_series=["Signal"])
    changed = _univariate_record(name_of_series=["Signal"], answer="D", ground_truth_value="4.0")

    for prepare in (prepare_numerical_input, prepare_visual_input, prepare_multimodal_input):
        prepared_original = prepare(original, "numerical_reasoning")
        prepared_changed = prepare(changed, "numerical_reasoning")
        assert prepared_original["prompt"] == prepared_changed["prompt"]
        assert "ground_truth_value" not in prepared_original["prompt"]
        assert '"answer"' not in prepared_original["prompt"]


def test_original_answer_choices_remain_available() -> None:
    record = _univariate_record(name_of_series=["Signal"])
    numerical = prepare_numerical_input(record, "numerical_reasoning")
    visual = prepare_visual_input(record, "numerical_reasoning")
    multimodal = prepare_multimodal_input(record, "numerical_reasoning")

    for prepared in (numerical, visual, multimodal):
        assert "A. 1.0" in prepared["prompt"]
        assert "D. 4.0" in prepared["prompt"]


def test_missing_charts_do_not_prevent_numerical_preparation(tmp_path: Path) -> None:
    record = _univariate_record()
    prepared_numerical = prepare_numerical_input(record, "numerical_reasoning")
    prepared_visual = prepare_visual_input(
        record, "numerical_reasoning", image_jpeg=None, generate_chart=False
    )

    assert prepared_numerical["prompt"]
    assert prepared_numerical["image_jpeg"] is None
    assert prepared_visual["image_jpeg"] is None
    assert prepared_visual["messages"] is None
    assert load_chart_jpeg(chart_path_for_task("numerical_reasoning", 0, tmp_path)) is None


def test_perception_numerical_fills_placeholders_and_visual_does_not() -> None:
    question = (
        "This is the time series data: <ts><ts/>. Where is the anomaly?\n\n"
        "A. Beginning\nB. Middle\nC. End\n"
    )
    record = {
        "question": question,
        "timeseries": [[0.1, 0.2, 0.3, 0.4, 0.5]],
        "answer": "B",
        "category": "Anolmaly Detection",
    }
    numerical = prepare_numerical_input(record, "perception")
    visual = prepare_visual_input(record, "perception")
    multimodal = prepare_multimodal_input(record, "perception")

    assert "<ts><ts/>" not in numerical["prompt"]
    assert "0.10,0.20,0.30,0.40,0.50" in numerical["prompt"]
    assert "A. Beginning" in numerical["prompt"]
    assert "<ts><ts/>" in visual["prompt"]
    assert "<ts><ts/>" in multimodal["prompt"]
    assert "A. Beginning" in visual["prompt"]


@pytest.mark.skipif(
    not Path("data/raw/tsrbench/reasoning/numerical_reasoning.jsonl").exists(),
    reason="TSRBench dataset is not available",
)
def test_representative_preparation_across_all_tasks() -> None:

    tasks = [
        "perception",
        "causal_reasoning",
        "inductive_reasoning",
        "numerical_reasoning",
        "temporal_relation_reasoning",
        "etiological_reasoning",
        "abductive_reasoning",
        "deductive_reasoning",
        "time_series_forecasting",
        "event_prediction",
        "qualitative_decision",
        "quantitative_decision",
    ]
    for task in tasks:
        record = load_task(task)[0]
        numerical = prepare_numerical_input(record, task)
        multimodal = prepare_multimodal_input(record, task, generate_chart=False)
        visual = prepare_visual_input(record, task, generate_chart=False)

        assert numerical["prompt"]
        assert numerical["image_jpeg"] is None
        assert visual["prompt"]
        assert multimodal["prompt"]
        if task == "qualitative_decision":
            assert record["condition"] not in numerical["prompt"]
            assert record["condition"] not in visual["prompt"]
            assert record["condition"] not in multimodal["prompt"]
        if task == "perception":
            assert "A. " in numerical["prompt"]
            assert "<ts><ts/>" not in numerical["prompt"]
            assert "<ts><ts/>" in visual["prompt"]
            assert "<ts><ts/>" in multimodal["prompt"]
