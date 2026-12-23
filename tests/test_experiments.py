"""Tests for persistence, reuse, and experiment execution."""

import json
from pathlib import Path
from types import SimpleNamespace

from experiments import (
    create_experiment,
    execute_observation,
    list_observations,
    observation_from_selection,
    plan_experiment,
    run_experiment,
    select_observations,
    token_cache_key,
)
from inference import input_fingerprint, prepare_configuration_input
from results import efficiency_row, list_experiments, load_jsonl_records, unique_prediction_records


class FakeCompletions:
    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self.answers.pop(0)
        return SimpleNamespace(
            id=f"req_{len(self.calls)}",
            model=kwargs["model"],
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=4,
                total_tokens=14,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
        )


class FakeClient:
    def __init__(self, answers: list[str]):
        self.chat = SimpleNamespace(completions=FakeCompletions(answers))


class FailingCompletions:
    def __init__(self, error: Exception):
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        raise self.error


class FailingClient:
    def __init__(self, error: Exception):
        self.chat = SimpleNamespace(completions=FailingCompletions(error))


def _write_dataset(root: Path) -> None:
    task_dir = root / "reasoning"
    task_dir.mkdir(parents=True)
    records = [
        {
            "question": "Estimate the value from the series.",
            "domain": "Seismology",
            "timeseries": [[0.1, 0.2, 0.3]],
            "choices": ["1.0", "2.0", "3.0", "4.0"],
            "answer": "B",
            "name_of_series": ["Signal"],
        },
        {
            "question": "Estimate the second value.",
            "domain": "Seismology",
            "timeseries": [[1.0, 2.0, 3.0]],
            "choices": ["1.0", "2.0", "3.0", "4.0"],
            "answer": "A",
            "name_of_series": ["Signal"],
        },
    ]
    path = task_dir / "numerical_reasoning.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    for relative in (
        "perception/perception.jsonl",
        "reasoning/causal_reasoning.jsonl",
        "reasoning/inductive_reasoning.jsonl",
        "reasoning/temporal_relation_reasoning.jsonl",
        "reasoning/etiological_reasoning.jsonl",
        "reasoning/abductive_reasoning.jsonl",
        "reasoning/deductive_reasoning.jsonl",
        "prediction/time_series_forecasting.jsonl",
        "prediction/event_prediction.jsonl",
        "decision/qualitative_decision.jsonl",
        "decision/quantitative_decision.jsonl",
    ):
        file_path = root / relative
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if not file_path.exists():
            file_path.write_text("", encoding="utf-8")


def test_selection_is_independent_of_model_and_uses_original_indices(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root)
    observations = list_observations(
        category="Reasoning",
        task="numerical_reasoning",
        dataset_root=dataset_root,
    )
    first = select_observations(observations, limit=1, seed=7)
    second = select_observations(observations, limit=1, seed=7)
    assert first[0]["observation_id"] == second[0]["observation_id"]
    assert first[0]["original_index"] in {0, 1}


def test_missing_jpeg_does_not_call_the_api(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root)
    observation = observation_from_selection("numerical_reasoning", 0, dataset_root)
    client = FakeClient(['{"reasoning": "x", "answer": "B"}'])
    result = execute_observation(
        experiment_id="exp",
        observation=observation,
        model="gpt-6-luna",
        configuration="visual",
        reuse_existing=False,
        experiments_root=tmp_path / "experiments",
        charts_root=tmp_path / "charts",
        client=client,
        enable_tracing=False,
    )
    assert result["response_status"] == "missing_input"
    assert client.chat.completions.calls == []


def test_successful_and_failed_results_are_persisted(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [
        observation_from_selection("numerical_reasoning", 0, dataset_root),
        observation_from_selection("numerical_reasoning", 1, dataset_root),
    ]
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={"category": "Reasoning", "task": "numerical_reasoning"},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    client = FakeClient(
        [
            '{"reasoning": "ok", "answer": "B"}',
            "not-json",
        ]
    )
    loaded = run_experiment(
        experiment["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    assert len(records) == 2
    assert records[0]["response_status"] == "correct"
    assert records[1]["response_status"] == "invalid"
    assert records[1]["raw_response"] == "not-json"
    assert loaded["config"]["status"] == "completed"


def test_reuse_and_changed_input_and_forced_fresh_inference(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [observation_from_selection("numerical_reasoning", 0, dataset_root)]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    client = FakeClient(['{"reasoning": "ok", "answer": "B"}'])
    run_experiment(
        first["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    assert len(client.chat.completions.calls) == 1

    reused_experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    reused_client = FakeClient(['{"reasoning": "new", "answer": "A"}'])
    run_experiment(
        reused_experiment["path"],
        selected,
        client=reused_client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    reused_records = unique_prediction_records(
        load_jsonl_records(reused_experiment["path"] / "results.jsonl")
    )
    assert reused_client.chat.completions.calls == []
    assert reused_records[0]["reused"] is True
    assert reused_records[0]["originating_result_id"]

    fresh = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    fresh_client = FakeClient(['{"reasoning": "fresh", "answer": "B"}'])
    run_experiment(
        fresh["path"],
        selected,
        client=fresh_client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    assert len(fresh_client.chat.completions.calls) == 1

    prepared = prepare_configuration_input(
        selected[0]["record"], "numerical_reasoning", "numerical", None
    )
    original = input_fingerprint(
        model="gpt-6-luna",
        configuration="numerical",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"],
        image_jpeg=None,
    )
    changed = input_fingerprint(
        model="gpt-6.1-terra",
        configuration="numerical",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"],
        image_jpeg=None,
    )
    assert original != changed


def test_interrupted_execution_continues_in_a_new_experiment_with_reuse(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [
        observation_from_selection("numerical_reasoning", 0, dataset_root),
        observation_from_selection("numerical_reasoning", 1, dataset_root),
    ]
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={
            "category": "Reasoning",
            "task": "numerical_reasoning",
            "domain": "All",
        },
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    first_client = FakeClient(['{"reasoning": "ok", "answer": "B"}'])
    run_experiment(
        experiment["path"],
        selected[:1],
        client=first_client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    historical = (experiment["path"] / "results.jsonl").read_text(encoding="utf-8")
    continued = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={
            "category": "Reasoning",
            "task": "numerical_reasoning",
            "domain": "All",
        },
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    plan = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        cache_path=tmp_path / "token_estimates.json",
    )
    assert plan["selected"] == 2
    assert plan["reusable"] == 1
    assert plan["new_requests"] == 1
    continue_client = FakeClient(['{"reasoning": "ok", "answer": "A"}'])
    run_experiment(
        continued["path"],
        selected,
        client=continue_client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    records = unique_prediction_records(load_jsonl_records(continued["path"] / "results.jsonl"))
    assert len(continue_client.chat.completions.calls) == 1
    assert records[0]["reused"] is True
    assert records[0]["originating_experiment_id"] == experiment["experiment_id"]
    assert records[1]["reused"] is False
    assert {record["observation_id"] for record in records} == {
        selected[0]["observation_id"],
        selected[1]["observation_id"],
    }
    assert (experiment["path"] / "results.jsonl").read_text(encoding="utf-8") == historical
    assert continued["experiment_id"] != experiment["experiment_id"]


def test_historical_purpose_does_not_prevent_reuse(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [observation_from_selection("numerical_reasoning", 0, dataset_root)]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    config_path = first["path"] / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["purpose"] = "development"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    run_experiment(
        first["path"],
        selected,
        client=FakeClient(['{"reasoning": "ok", "answer": "B"}']),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    reused = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    client = FakeClient(['{"reasoning": "fresh", "answer": "A"}'])
    run_experiment(
        reused["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    records = unique_prediction_records(load_jsonl_records(reused["path"] / "results.jsonl"))
    assert client.chat.completions.calls == []
    assert records[0]["reused"] is True
    assert "purpose" not in reused["config"]
    historical = next(
        item
        for item in list_experiments(experiments_root)
        if item["experiment_id"] == first["experiment_id"]
    )
    assert historical["config"]["purpose"] == "development"


def test_changed_model_configuration_or_parameters_prevent_reuse(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [observation_from_selection("numerical_reasoning", 0, dataset_root)]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    run_experiment(
        first["path"],
        selected,
        client=FakeClient(['{"reasoning": "ok", "answer": "B"}']),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    prepared = prepare_configuration_input(
        selected[0]["record"], "numerical_reasoning", "numerical", None
    )
    original = input_fingerprint(
        model="gpt-6-luna",
        configuration="numerical",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"],
        image_jpeg=None,
    )
    assert original != input_fingerprint(
        model="gpt-6.1-terra",
        configuration="numerical",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"],
        image_jpeg=None,
    )
    assert original != input_fingerprint(
        model="gpt-6-luna",
        configuration="multimodal",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"],
        image_jpeg=None,
    )
    assert original != input_fingerprint(
        model="gpt-6-luna",
        configuration="numerical",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"] + " changed",
        image_jpeg=None,
    )
    assert original != input_fingerprint(
        model="gpt-6-luna",
        configuration="numerical",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"],
        image_jpeg=None,
        parameters={"reasoning_effort": "high"},
    )

    terra = create_experiment(
        model="gpt-6.1-terra",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    terra_client = FakeClient(['{"reasoning": "terra", "answer": "B"}'])
    run_experiment(
        terra["path"],
        selected,
        client=terra_client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    assert len(terra_client.chat.completions.calls) == 1


def test_safe_technical_failure_is_retried_and_invalid_response_is_reused(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [
        observation_from_selection("numerical_reasoning", 0, dataset_root),
        observation_from_selection("numerical_reasoning", 1, dataset_root),
    ]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    run_experiment(
        first["path"],
        selected[:1],
        client=FailingClient(RuntimeError("invalid_request")),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    run_experiment(
        first["path"],
        selected[1:],
        client=FakeClient(["not-json"]),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    first_records = unique_prediction_records(load_jsonl_records(first["path"] / "results.jsonl"))
    assert first_records[0]["response_status"] == "api_failure"
    assert first_records[1]["response_status"] == "invalid"
    plan = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        cache_path=tmp_path / "token_estimates.json",
    )
    assert plan["reusable"] == 1
    assert plan["retryable_failures"] == 1
    assert plan["ambiguous"] == 0
    continued = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    client = FakeClient(['{"reasoning": "ok", "answer": "B"}'])
    run_experiment(
        continued["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    records = unique_prediction_records(load_jsonl_records(continued["path"] / "results.jsonl"))
    assert len(client.chat.completions.calls) == 1
    assert records[0]["response_status"] == "correct"
    assert records[0]["reused"] is False
    assert records[1]["response_status"] == "invalid"
    assert records[1]["reused"] is True
    assert records[1]["raw_response"] == "not-json"


def test_ambiguous_request_requires_confirmation_before_retry(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [observation_from_selection("numerical_reasoning", 0, dataset_root)]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    run_experiment(
        first["path"],
        selected,
        client=FailingClient(TimeoutError("timeout")),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    plan = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        cache_path=tmp_path / "token_estimates.json",
    )
    assert plan["ambiguous"] == 1
    assert plan["executable_requests"] == 0
    blocked = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    blocked_client = FakeClient(['{"reasoning": "ok", "answer": "B"}'])
    run_experiment(
        blocked["path"],
        selected,
        client=blocked_client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    blocked_records = unique_prediction_records(
        load_jsonl_records(blocked["path"] / "results.jsonl")
    )
    assert blocked_client.chat.completions.calls == []
    assert blocked_records[0]["response_status"] == "ambiguous"

    confirmed = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    confirmed_client = FakeClient(['{"reasoning": "ok", "answer": "B"}'])
    run_experiment(
        confirmed["path"],
        selected,
        client=confirmed_client,
        enable_tracing=False,
        experiments_root=experiments_root,
        retry_ambiguous=True,
    )
    confirmed_records = unique_prediction_records(
        load_jsonl_records(confirmed["path"] / "results.jsonl")
    )
    assert len(confirmed_client.chat.completions.calls) == 1
    assert confirmed_records[0]["response_status"] == "correct"


def test_in_flight_request_is_ambiguous_after_interruption(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [observation_from_selection("numerical_reasoning", 0, dataset_root)]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    prepared = prepare_configuration_input(
        selected[0]["record"], "numerical_reasoning", "numerical", None
    )
    fingerprint = input_fingerprint(
        model="gpt-6-luna",
        configuration="numerical",
        task="numerical_reasoning",
        observation_index=0,
        prompt=prepared["prompt"],
        image_jpeg=None,
    )
    in_flight = {
        "observation_id": selected[0]["observation_id"],
        "input_hash": fingerprint,
        "response_status": "in_flight",
        "raw_response": None,
        "reused": False,
        "timestamp": "2026-12-23T00:00:00Z",
        "result_id": "inflight1",
    }
    (first["path"] / "results.jsonl").write_text(json.dumps(in_flight) + "\n", encoding="utf-8")
    plan = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        cache_path=tmp_path / "token_estimates.json",
    )
    assert plan["ambiguous"] == 1
    continued = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    client = FakeClient(['{"reasoning": "ok", "answer": "B"}'])
    run_experiment(
        continued["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    records = unique_prediction_records(load_jsonl_records(continued["path"] / "results.jsonl"))
    assert client.chat.completions.calls == []
    assert records[0]["response_status"] == "ambiguous"


def test_forced_fresh_execution_preserves_historical_results(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [observation_from_selection("numerical_reasoning", 0, dataset_root)]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    run_experiment(
        first["path"],
        selected,
        client=FakeClient(['{"reasoning": "ok", "answer": "B"}']),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    historical_config = (first["path"] / "config.json").read_text(encoding="utf-8")
    historical_results = (first["path"] / "results.jsonl").read_text(encoding="utf-8")
    fresh = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    client = FakeClient(['{"reasoning": "fresh", "answer": "B"}'])
    run_experiment(
        fresh["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    assert len(client.chat.completions.calls) == 1
    assert (first["path"] / "config.json").read_text(encoding="utf-8") == historical_config
    assert (first["path"] / "results.jsonl").read_text(encoding="utf-8") == historical_results
    assert fresh["experiment_id"] != first["experiment_id"]


def test_reused_predictions_are_not_counted_as_independent_calls(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root)
    selected = [observation_from_selection("numerical_reasoning", 0, dataset_root)]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    run_experiment(
        first["path"],
        selected,
        client=FakeClient(['{"reasoning": "ok", "answer": "B"}']),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    reused = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    run_experiment(
        reused["path"],
        selected,
        client=FakeClient(['{"reasoning": "new", "answer": "A"}']),
        enable_tracing=False,
        experiments_root=experiments_root,
    )
    loaded = next(
        item
        for item in list_experiments(experiments_root)
        if item["experiment_id"] == reused["experiment_id"]
    )
    row = efficiency_row(loaded)
    records = unique_prediction_records(loaded["records"])
    assert records[0]["reused"] is True
    assert records[0]["originating_result_id"]
    assert (
        records[0]["langfuse_trace_id"]
        == unique_prediction_records(load_jsonl_records(first["path"] / "results.jsonl"))[0][
            "langfuse_trace_id"
        ]
    )
    assert row["actual_llm_calls"] == 0
    assert row["reused_predictions"] == 1
    assert row["incremental_estimated_cost_usd"] == 0.0


def test_plan_experiment_reuses_token_cache_and_invalidates_on_key_change(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    charts_root = tmp_path / "charts"
    experiments_root = tmp_path / "experiments"
    cache_path = tmp_path / "token_estimates.json"
    _write_dataset(dataset_root)
    selected = [
        observation_from_selection("numerical_reasoning", 0, dataset_root),
        observation_from_selection("numerical_reasoning", 1, dataset_root),
    ]
    first = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        experiments_root=experiments_root,
        charts_root=charts_root,
        dataset_root=dataset_root,
        cache_path=cache_path,
    )
    assert first["selected"] == 2
    assert first["new_requests"] == 2
    assert first["estimated_input_tokens"] is not None
    assert first["estimated_cost_usd_low"] is not None
    assert first["estimated_remaining_expenditure_usd_high"] is not None
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    original_tokens = cached["observations"]["numerical_reasoning:0000"]["numerical"][
        "estimated_text_tokens"
    ]
    cached["observations"]["numerical_reasoning:0000"]["numerical"]["estimated_text_tokens"] = 1
    cached["observations"]["numerical_reasoning:0000"]["numerical"]["estimated_input_tokens"] = 60
    cache_path.write_text(json.dumps(cached), encoding="utf-8")
    second = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        experiments_root=experiments_root,
        charts_root=charts_root,
        dataset_root=dataset_root,
        cache_path=cache_path,
    )
    reused_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert (
        reused_cache["observations"]["numerical_reasoning:0000"]["numerical"][
            "estimated_text_tokens"
        ]
        == 1
    )
    assert second["estimated_input_tokens"] != first["estimated_input_tokens"]

    cached["key"]["tokenizer"] = "changed"
    cache_path.write_text(json.dumps(cached), encoding="utf-8")
    plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        experiments_root=experiments_root,
        charts_root=charts_root,
        dataset_root=dataset_root,
        cache_path=cache_path,
    )
    refreshed = json.loads(cache_path.read_text(encoding="utf-8"))
    assert refreshed["key"] == token_cache_key(dataset_root=dataset_root, charts_root=charts_root)
    assert (
        refreshed["observations"]["numerical_reasoning:0000"]["numerical"]["estimated_text_tokens"]
        == original_tokens
    )
