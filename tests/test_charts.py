"""Tests for persisted TSRBench chart generation and reuse."""

import base64
from pathlib import Path

from generate_charts import persist_observation_chart
from tsrbench import (
    chart_path,
    chart_path_for_task,
    generate_observation_chart,
    is_valid_chart_file,
    load_chart_jpeg,
    missing_chart_message,
    prepare_multimodal_input,
    prepare_persisted_multimodal_input,
    public_record,
    save_chart_jpeg,
)


def _univariate_record(**overrides) -> dict:
    record = {
        "question": "Estimate the value from the series.",
        "domain": "Seismology",
        "timeseries": [[0.123, 1.0, -2.5, 3.14159]],
        "choices": ["1.0", "2.0", "3.0", "4.0"],
        "answer": "B",
        "ground_truth_value": "2.0",
        "type": "Reasoning",
    }
    record.update(overrides)
    return record


def test_chart_path_construction(tmp_path: Path) -> None:
    path = chart_path("Reasoning", "numerical_reasoning", 0, tmp_path)
    assert path == tmp_path / "reasoning" / "numerical_reasoning" / "0000.jpg"
    assert chart_path("Decision", "qualitative_decision", 12, tmp_path) == (
        tmp_path / "decision" / "qualitative_decision" / "0012.jpg"
    )
    assert chart_path_for_task("causal_reasoning", 7, tmp_path) == (
        tmp_path / "reasoning" / "causal_reasoning" / "0007.jpg"
    )


def test_save_and_load_identical_jpeg_bytes(tmp_path: Path) -> None:
    image_jpeg = generate_observation_chart(_univariate_record(), "numerical_reasoning")
    path = chart_path("Reasoning", "numerical_reasoning", 0, tmp_path)

    save_chart_jpeg(path, image_jpeg)
    loaded = load_chart_jpeg(path)

    assert loaded == image_jpeg
    assert path.read_bytes() == image_jpeg


def test_skip_valid_existing_chart(tmp_path: Path) -> None:
    record = _univariate_record()
    first = persist_observation_chart(record, "numerical_reasoning", 0, tmp_path)
    path = chart_path_for_task("numerical_reasoning", 0, tmp_path)
    original_bytes = path.read_bytes()
    original_mtime = path.stat().st_mtime_ns

    second = persist_observation_chart(record, "numerical_reasoning", 0, tmp_path)

    assert first == "generated"
    assert second == "skipped"
    assert path.read_bytes() == original_bytes
    assert path.stat().st_mtime_ns == original_mtime


def test_regenerate_corrupted_chart(tmp_path: Path) -> None:
    record = _univariate_record()
    path = chart_path_for_task("numerical_reasoning", 0, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not-a-jpeg")

    status = persist_observation_chart(record, "numerical_reasoning", 0, tmp_path)
    loaded = load_chart_jpeg(path)

    assert status == "generated"
    assert is_valid_chart_file(path)
    assert loaded is not None
    assert loaded.startswith(b"\xff\xd8")


def test_missing_chart_handling(tmp_path: Path) -> None:
    path = chart_path_for_task("numerical_reasoning", 0, tmp_path)
    record = _univariate_record()

    assert load_chart_jpeg(path) is None
    assert "generate_charts.py" in missing_chart_message(path)

    prepared = prepare_multimodal_input(record, "numerical_reasoning", generate_chart=False)
    assert prepared["prompt"]
    assert prepared["text_representation"]
    assert prepared["image_jpeg"] is None
    assert prepared["messages"] is None

    try:
        prepare_persisted_multimodal_input(record, "numerical_reasoning", 0, tmp_path)
    except FileNotFoundError as exc:
        assert "generate_charts.py" in str(exc)
    else:
        raise AssertionError("Missing charts should raise FileNotFoundError")


def test_ground_truth_isolation_with_persisted_charts(tmp_path: Path) -> None:
    original = _univariate_record()
    changed = _univariate_record(answer="D", ground_truth_value="4.0")
    persist_observation_chart(original, "numerical_reasoning", 0, tmp_path)

    prepared_original = prepare_persisted_multimodal_input(
        original, "numerical_reasoning", 0, tmp_path
    )
    prepared_changed = prepare_persisted_multimodal_input(
        changed, "numerical_reasoning", 0, tmp_path
    )

    assert prepared_original["prompt"] == prepared_changed["prompt"]
    assert prepared_original["image_jpeg"] == prepared_changed["image_jpeg"]
    assert "ground_truth_value" not in prepared_original["prompt"]
    assert public_record(original).keys().isdisjoint({"answer", "ground_truth_value"})


def test_reuse_saved_jpeg_bytes_in_multimodal_messages(tmp_path: Path) -> None:
    record = _univariate_record()
    persist_observation_chart(record, "numerical_reasoning", 0, tmp_path)
    path = chart_path_for_task("numerical_reasoning", 0, tmp_path)
    saved_bytes = path.read_bytes()

    prepared = prepare_persisted_multimodal_input(record, "numerical_reasoning", 0, tmp_path)
    image_url = prepared["messages"][0]["content"][1]["image_url"]["url"]
    encoded = image_url.removeprefix("data:image/jpeg;base64,")

    assert prepared["image_jpeg"] == saved_bytes
    assert base64.b64decode(encoded) == saved_bytes
