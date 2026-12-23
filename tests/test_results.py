"""Tests for aggregation, comparison, published references, and JSONL loading."""

from pathlib import Path

import pytest

from results import (
    common_observation_ids,
    compatible_experiments,
    detailed_benchmark_row,
    efficiency_row,
    experiment_summary_row,
    load_jsonl_records,
    load_published_results,
    published_benchmark_rows,
    summarize_records,
    unique_prediction_records,
)


def _record(**overrides) -> dict:
    record = {
        "result_id": "r1",
        "observation_id": "numerical_reasoning:0000",
        "task": "numerical_reasoning",
        "category": "Reasoning",
        "response_status": "correct",
        "reused": False,
        "input_tokens": 10,
        "output_tokens": 4,
        "estimated_cost_usd": 0.01,
        "latency_seconds": 1.2,
    }
    record.update(overrides)
    return record


def test_accuracy_aggregation_and_unavailable_missing_results() -> None:
    records = [
        _record(response_status="correct"),
        _record(
            result_id="r2",
            observation_id="numerical_reasoning:0001",
            response_status="incorrect",
        ),
        _record(
            result_id="r3",
            observation_id="numerical_reasoning:0002",
            response_status="invalid",
        ),
        _record(
            result_id="r4",
            observation_id="perception:0000",
            task="perception",
            category="Perception",
            perception_category="Pattern Recognition",
            response_status="correct",
        ),
    ]
    summary = summarize_records(records, selected_count=4)
    assert summary["benchmark_accuracy"] == 2 / 3
    assert summary["strict_accuracy"] == 2 / 4
    assert summary["invalid"] == 1
    experiment = {
        "experiment_id": "exp",
        "config": {
            "purpose": "evaluation",
            "model": "gpt-6-luna",
            "configuration": "numerical",
            "selected_observation_ids": [record["observation_id"] for record in records],
        },
        "records": records,
    }
    row = experiment_summary_row(experiment)
    assert row["prediction_accuracy"] is None
    detailed = detailed_benchmark_row(experiment)
    assert detailed["NR"] == 0.5
    assert detailed["PR"] == 1.0
    assert detailed["TSF"] is None


def test_common_observation_comparison() -> None:
    first = {
        "records": [
            _record(observation_id="a"),
            _record(observation_id="b", result_id="r2"),
            _record(observation_id="d", result_id="r5", response_status="invalid"),
        ]
    }
    second = {
        "records": [
            _record(observation_id="b", result_id="r3"),
            _record(observation_id="c", result_id="r4"),
            _record(observation_id="d", result_id="r6", response_status="incorrect"),
        ]
    }
    assert common_observation_ids([first, second]) == {"b"}


def test_paired_comparison_keeps_original_coverage() -> None:
    experiment = {
        "experiment_id": "exp",
        "config": {
            "model": "gpt-6-luna",
            "configuration": "numerical",
            "selected_observation_ids": [
                "numerical_reasoning:0000",
                "numerical_reasoning:0001",
            ],
        },
        "records": [
            _record(observation_id="numerical_reasoning:0000", response_status="correct"),
            _record(
                result_id="r2",
                observation_id="numerical_reasoning:0001",
                response_status="invalid",
            ),
        ],
    }
    unfiltered = experiment_summary_row(experiment)
    filtered = experiment_summary_row(experiment, {"numerical_reasoning:0000"})
    assert unfiltered["selected"] == 2
    assert unfiltered["coverage"] == 0.5
    assert unfiltered["scored"] == 1
    assert filtered["selected"] == 2
    assert filtered["coverage"] == 0.5
    assert filtered["scored"] == 1
    assert filtered["overall_accuracy"] == 1.0


def test_published_reference_loading() -> None:
    payload = load_published_results()
    rows = published_benchmark_rows()
    assert payload["source"]["table"] == "Table 2"
    assert len(rows) == 3
    assert rows[0]["source"] == "published_reference"
    assert rows[0]["Overall"] == 55.5
    assert rows[2]["SA"] == 70.8


def test_in_flight_records_are_ignored_when_scoring() -> None:
    records = [
        _record(response_status="in_flight", result_id="inflight"),
        _record(response_status="correct", result_id="done"),
    ]
    unique = unique_prediction_records(records)
    assert len(unique) == 1
    assert unique[0]["result_id"] == "done"
    summary = summarize_records(records, selected_count=1)
    assert summary["correct"] == 1
    assert summary["attempted"] == 1


def test_incomplete_jsonl_line_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text('{"observation_id": "a"}\n{"observation_id":', encoding="utf-8")
    records = load_jsonl_records(path)
    assert records == [{"observation_id": "a"}]


def test_historical_purpose_is_ignored_when_listing_experiments() -> None:
    experiments = [
        {"experiment_id": "a", "config": {"purpose": "development"}, "records": []},
        {"experiment_id": "b", "config": {"purpose": "evaluation"}, "records": []},
        {"experiment_id": "c", "config": {}, "records": []},
    ]
    assert [item["experiment_id"] for item in compatible_experiments(experiments)] == [
        "a",
        "b",
        "c",
    ]


def test_efficiency_recomputes_historical_cache_write_cost() -> None:
    experiment = {
        "experiment_id": "exp",
        "config": {"model": "gpt-6-luna", "configuration": "multimodal"},
        "records": [
            _record(
                model_requested="gpt-6-luna",
                input_tokens=1486,
                output_tokens=467,
                cached_input_tokens=0,
                cache_write_tokens=1483,
                reasoning_tokens=344,
                estimated_cost_usd=0.000567475,
            )
        ],
    }
    row = efficiency_row(experiment)
    assert row["underlying_estimated_cost_usd"] == pytest.approx(0.000419175)
    assert row["incremental_estimated_cost_usd"] == pytest.approx(0.000419175)
    assert row["actual_llm_calls"] == 1
    assert row["reused_predictions"] == 0


def test_missing_and_ambiguous_records_are_not_counted_as_llm_calls() -> None:
    experiment = {
        "experiment_id": "exp",
        "config": {"model": "gpt-6-luna", "configuration": "visual"},
        "records": [
            _record(response_status="missing_input", reused=False, estimated_cost_usd=None),
            _record(
                result_id="r2",
                observation_id="numerical_reasoning:0001",
                response_status="ambiguous",
                reused=False,
                estimated_cost_usd=None,
            ),
        ],
    }
    row = efficiency_row(experiment)
    assert row["actual_llm_calls"] == 0
    assert row["incremental_estimated_cost_usd"] == 0.0
