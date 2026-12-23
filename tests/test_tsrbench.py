"""Tests for TSRBench loading and multimodal input preparation."""

import json
from pathlib import Path

from tsrbench import (
    extract_perception_choices,
    format_choices,
    format_timeseries_as_text,
    load_jsonl,
    load_task,
    observation_domain,
    prepare_multimodal_input,
    public_record,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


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


def _multivariate_record(**overrides) -> dict:
    record = {
        "question": "Compare the two series.",
        "domain": "Energy",
        "name_of_series": ["Wind Speed (m/s)", "Power Output (MW)"],
        "timeseries": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.5]],
        "choices": ["A1", "B1", "C1", "D1"],
        "answer": "C",
        "ground_truth_value": "C1",
        "type": "Reasoning",
        "task": "Advanced Mathematical Reasoning",
    }
    record.update(overrides)
    return record


def test_load_jsonl_preserves_order_and_indices(tmp_path: Path) -> None:
    path = tmp_path / "numerical_reasoning.jsonl"
    records = [_univariate_record(question="first"), _multivariate_record(question="second")]
    _write_jsonl(path, records)

    loaded = load_jsonl(path)

    assert len(loaded) == 2
    assert loaded[0]["question"] == "first"
    assert loaded[1]["question"] == "second"
    assert loaded[0]["timeseries"] == records[0]["timeseries"]
    assert loaded[1]["name_of_series"] == records[1]["name_of_series"]


def test_load_jsonl_rejects_malformed_records(tmp_path: Path) -> None:
    path = tmp_path / "numerical_reasoning.jsonl"
    path.write_text('{"question": "ok"}\n{bad json\n', encoding="utf-8")

    try:
        load_jsonl(path)
    except ValueError as exc:
        assert "line 2" in str(exc)
    else:
        raise AssertionError("Malformed JSONL should not be skipped")


def test_complete_numerical_sequence_is_preserved() -> None:
    record = _univariate_record()
    prepared = prepare_multimodal_input(record)

    assert prepared["series_lengths"] == [4]
    assert "0.12, 1.00, -2.50, 3.14" in prepared["text_representation"]
    assert prepared["text_representation"].count(",") == 3


def test_numerical_formatting_uses_two_decimal_places() -> None:
    text = format_timeseries_as_text([[1.2, 3.456]], ["Signal"])
    assert text == "Signal: [1.20, 3.46]"


def test_missing_series_names_use_original_fallbacks() -> None:
    record = _univariate_record()
    prepared = prepare_multimodal_input(record)

    assert prepared["series_names"] is None
    assert prepared["text_representation"].startswith("Series 1:")
    assert prepared["image_jpeg"].startswith(b"\xff\xd8")


def test_single_series_chart_generation() -> None:
    image = prepare_multimodal_input(_univariate_record())["image_jpeg"]
    assert image.startswith(b"\xff\xd8")
    assert len(image) > 100


def test_multivariate_chart_generation() -> None:
    prepared = prepare_multimodal_input(_multivariate_record())
    assert prepared["series_count"] == 2
    assert prepared["series_lengths"] == [3, 3]
    assert prepared["image_jpeg"].startswith(b"\xff\xd8")
    assert "Wind Speed (m/s): [1.00, 2.00, 3.00]" in prepared["text_representation"]
    assert "Power Output (MW): [4.00, 5.00, 6.50]" in prepared["text_representation"]


def test_prompt_construction_matches_original_structure() -> None:
    record = _multivariate_record()
    prepared = prepare_multimodal_input(record)
    prompt = prepared["prompt"]

    assert prompt.startswith(
        "You are provided with time series data in BOTH text format and visual format (image)."
    )
    assert "**Text Representation:**" in prompt
    assert "**Question:**\nCompare the two series." in prompt
    assert "**Options:**\nA. A1\nB. B1\nC. C1\nD. D1\n" in prompt
    assert prompt.endswith(
        "Analyze the time series using both the numerical data and the visualization. "
    )
    assert format_choices(record["choices"]) == "A. A1\nB. B1\nC. C1\nD. D1\n"

    message = prepared["messages"][0]
    assert message["role"] == "user"
    assert message["content"][0]["type"] == "text"
    assert message["content"][0]["text"] == prompt
    assert message["content"][1]["type"] == "image_url"
    assert message["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_ground_truth_is_excluded_from_inference_input() -> None:
    original = _univariate_record()
    changed = _univariate_record(answer="D", ground_truth_value="4.0")

    prepared_original = prepare_multimodal_input(original)
    prepared_changed = prepare_multimodal_input(changed)

    assert prepared_original["prompt"] == prepared_changed["prompt"]
    assert prepared_original["image_jpeg"] == prepared_changed["image_jpeg"]
    assert "ground_truth_value" not in prepared_original["prompt"]
    assert public_record(original).keys().isdisjoint({"answer", "ground_truth_value"})


def test_load_task_preserves_original_indices(tmp_path: Path) -> None:
    dataset_root = tmp_path / "tsrbench"
    path = dataset_root / "reasoning" / "causal_reasoning.jsonl"
    path.parent.mkdir(parents=True)
    records = [
        {
            "question": "first",
            "domain": "Nature",
            "name_of_series": ["A"],
            "timeseries": [[1.0, 2.0]],
            "choices": [[[1.0]]],
            "answer": "A",
        },
        {
            "question": "second",
            "domain": "Nature",
            "name_of_series": ["B"],
            "timeseries": [[3.0, 4.0]],
            "choices": [[[0.0]]],
            "answer": "B",
        },
    ]
    _write_jsonl(path, records)

    loaded = load_task("causal_reasoning", dataset_root)
    matching = [(index, record) for index, record in enumerate(loaded) if record["question"]]

    assert [index for index, _ in matching] == [0, 1]
    assert loaded[1]["question"] == "second"


def test_temporal_chart_filters_timestamp_channel() -> None:
    record = {
        "question": "Order the events.",
        "domain": "AUS_AGR",
        "name_of_series": ["Time Stamps", "GoldSteinScale"],
        "timeseries": [["2021-01-01", "2021-01-02", "2021-01-03"], [1.9, 1.9, 2.8]],
        "choices": {"A": "(1)(2)", "B": "(2)(1)"},
        "answer": "A",
    }
    prepared = prepare_multimodal_input(record, "temporal_relation_reasoning")

    assert prepared["series_lengths"] == [3, 3]
    assert "Time Stamps: [2021-01-01, 2021-01-02, 2021-01-03]" in prepared["text_representation"]
    assert "GoldSteinScale: [1.90, 1.90, 2.80]" in prepared["text_representation"]
    assert prepared["image_jpeg"].startswith(b"\xff\xd8")
    assert "**Options:**\n\nA. (1)(2)\nB. (2)(1)\n" in prepared["prompt"]


def test_etiological_chart_filters_time_channel() -> None:
    record = {
        "question": "Classify the star.",
        "domain": "Astrophysics",
        "name_of_series": ["Time", "Magnitude", "Magnitude Error"],
        "timeseries": [[0.0, 1.5, 2.0], [18.02, 17.86, 17.81], [0.01, 0.02, 0.01]],
        "choices": ["RR Lyrae", "Cepheids"],
        "answer": "B",
    }
    prepared = prepare_multimodal_input(record, "etiological_reasoning")

    assert prepared["series_count"] == 3
    assert "Time: [0.00, 1.50, 2.00]" in prepared["text_representation"]
    assert prepared["image_jpeg"].startswith(b"\xff\xd8")


def test_perception_embedded_choices_and_placeholders() -> None:
    question = (
        "This is the time series data: <ts><ts/>. Where is the anomaly?\n\n"
        "A. Beginning\nB. Middle\nC. End\n"
    )
    record = {
        "question": question,
        "timeseries": [[0.1, 0.2, 0.3]],
        "answer": "B",
        "category": "Anolmaly Detection",
    }
    prepared = prepare_multimodal_input(record, "perception")

    assert extract_perception_choices(question) == ["Beginning", "Middle", "End"]
    assert observation_domain(record) is None
    assert "<ts><ts/>" in prepared["prompt"]
    assert prepared["review_required"]
    assert prepared["choice_text"] == ""
    assert "answer" not in prepared["prompt"]


def test_causal_matrix_choices_use_original_string_formatting() -> None:
    matrix = [[0.0, 1.0], [0.0, 0.0]]
    record = {
        "question": "Which matrix is causal?",
        "domain": "Nature",
        "name_of_series": ["River 1", "River 2"],
        "timeseries": [[1.0, 2.0], [3.0, 4.0]],
        "choices": [matrix, [[1.0, 0.0], [0.0, 1.0]]],
        "answer": "A",
    }
    prepared = prepare_multimodal_input(record, "causal_reasoning")

    assert f"A. {matrix}" in prepared["choice_text"]
    assert prepared["review_required"]


def test_forecasting_name_mismatch_keeps_complete_series() -> None:
    record = {
        "question": "Which future close path is plausible?",
        "domain": "Finance",
        "name_of_series": ["Closing Price"],
        "timeseries": [[1.0, 2.0], [1.1, 2.1], [0.9, 1.9], [1.05, 2.05]],
        "choices": {"A": "[1.0, 1.1]", "B": "[2.0, 2.1]"},
        "answer": "A",
    }
    prepared = prepare_multimodal_input(record, "time_series_forecasting")

    assert prepared["series_count"] == 4
    assert prepared["series_lengths"] == [2, 2, 2, 2]
    assert prepared["text_representation"].startswith("Closing Price: [1.00, 2.00]")
    assert "Series 2: [1.10, 2.10]" in prepared["text_representation"]
    assert prepared["review_required"]


def test_abductive_preparation_uses_original_schema() -> None:
    record = {
        "game_filename": "game.csv",
        "multiple_choice_question": {
            "question": "What happened?",
            "choices": ["dunk", "timeout"],
            "answer": "A",
        },
        "critical_moment": {"after": {"score": "5 - 4"}},
        "context": {
            "history_events": ["tipoff"],
            "history_times": ["12:00-1st"],
            "future_events": ["rebound"],
            "future_times": ["9:27-1st"],
        },
        "numerical_time_series": {
            "Team A_Score": {"history": [0], "future": [5, 5]},
            "Team B_Score": {"history": [0], "future": [4, 4]},
            "wp_Team A": {"history": [0.2], "future": [0.3, 0.0]},
            "wp_Team B": {"history": [0.8], "future": [0.7, 1.0]},
        },
    }
    prepared = prepare_multimodal_input(record, "abductive_reasoning")
    changed = json.loads(json.dumps(record))
    changed["multiple_choice_question"]["answer"] = "B"
    changed["critical_moment"] = {"after": {"score": "0 - 0"}}
    prepared_changed = prepare_multimodal_input(changed, "abductive_reasoning")

    assert prepared["prompt"].startswith("You are an expert in basketball game analysis.")
    assert "12:00-1st | 0.200 | 0.800" in prepared["prompt"]
    assert "After critical event | 0.300 | 0.700" in prepared["prompt"]
    assert "9:27-1st | 0.000 | 1.000" in prepared["prompt"]
    assert prepared["image_jpeg"].startswith(b"\xff\xd8")
    assert prepared["review_required"]
    assert prepared["prompt"] == prepared_changed["prompt"]
    assert prepared["image_jpeg"] == prepared_changed["image_jpeg"]
    assert public_record(record)["multiple_choice_question"].keys().isdisjoint({"answer"})


def test_qualitative_condition_is_excluded_from_model_input() -> None:
    record = {
        "question": "What is the most appropriate clinical management?",
        "timeseries": [[0.1, 0.2], [0.3, 0.4]],
        "name_of_series": ["ECG Lead I", "ECG Lead II"],
        "choices": ["observe", "treat"],
        "answer": "A",
        "condition": "long qt-interval",
        "original_question": "Is the QT interval prolonged?",
    }
    changed = dict(record)
    changed["answer"] = "B"
    changed["condition"] = "normal"
    changed["original_question"] = "Changed"

    prepared = prepare_multimodal_input(record, "qualitative_decision")
    prepared_changed = prepare_multimodal_input(changed, "qualitative_decision")

    assert prepared["prompt"] == prepared_changed["prompt"]
    assert prepared["image_jpeg"] == prepared_changed["image_jpeg"]
    assert "long qt-interval" not in prepared["prompt"]
    assert public_record(record).keys().isdisjoint({"answer", "condition", "original_question"})


def test_missing_domain_is_supported() -> None:
    record = {
        "question": "Choose a strategy.",
        "timeseries": [[1.0, 2.0, 3.0]],
        "name_of_series": ["MO"],
        "choices": ["A) SMA", "B) MACD"],
        "answer": "A",
    }
    assert observation_domain(record) is None
    prepared = prepare_multimodal_input(record, "quantitative_decision")
    assert prepared["image_jpeg"].startswith(b"\xff\xd8")


def test_load_jsonl_reads_records_without_trailing_newline(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    path.write_text('{"question": "one"}\n{"question": "two"}', encoding="utf-8")
    loaded = load_jsonl(path)
    assert [record["question"] for record in loaded] == ["one", "two"]
