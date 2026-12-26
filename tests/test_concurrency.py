"""Tests for bounded concurrent experiment execution."""

from __future__ import annotations

import json
import os
import shutil
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import (
    ExperimentLockError,
    PersistenceError,
    acquire_global_lock,
    create_experiment,
    launch_experiment,
    observation_from_selection,
    pid_is_running,
    plan_experiment,
    release_lock,
    run_experiment,
)
from inference import RateLimiter, input_fingerprint, prepare_configuration_input
from results import efficiency_row, load_jsonl_records, unique_prediction_records


class ConcurrentCompletions:
    def __init__(
        self,
        *,
        delay_for=None,
        error_for=None,
        answer='{"reasoning": "ok", "answer": "B"}',
    ):
        self.delay_for = delay_for or (lambda kwargs: 0.0)
        self.error_for = error_for
        self.answer = answer
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.metadata = []

    def create(self, **kwargs):
        delay = self.delay_for(kwargs)
        with self.lock:
            self.calls.append(kwargs)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.metadata.append(kwargs.get("metadata"))
            call_number = len(self.calls)
        self.started.set()
        self.release.wait()
        if delay:
            time.sleep(delay)
        try:
            if self.error_for is not None:
                error = self.error_for(kwargs, call_number)
                if error is not None:
                    raise error
            return SimpleNamespace(
                id=f"req_{call_number}",
                model=kwargs["model"],
                choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer))],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=4,
                    total_tokens=14,
                    prompt_tokens_details=None,
                    completion_tokens_details=None,
                ),
            )
        finally:
            with self.lock:
                self.active -= 1


class ConcurrentClient:
    def __init__(self, completions: ConcurrentCompletions):
        self.chat = SimpleNamespace(completions=completions)


def _write_dataset(root: Path, count: int = 6) -> None:
    task_dir = root / "reasoning"
    task_dir.mkdir(parents=True)
    records = []
    for index in range(count):
        records.append(
            {
                "question": f"Estimate value {index}.",
                "domain": "Seismology",
                "timeseries": [[0.1 * index, 0.2, 0.3]],
                "choices": ["1.0", "2.0", "3.0", "4.0"],
                "answer": "B",
                "name_of_series": ["Signal"],
            }
        )
    (task_dir / "numerical_reasoning.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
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


def _selected(dataset_root: Path, count: int) -> list[dict]:
    return [
        observation_from_selection("numerical_reasoning", index, dataset_root)
        for index in range(count)
    ]


def _run(tmp_path: Path, selected: list[dict], client, max_workers: int, **kwargs):
    experiments_root = tmp_path / "experiments"
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=kwargs.pop("reuse_existing", False),
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=tmp_path / "dataset",
        max_workers=max_workers,
    )
    loaded = run_experiment(
        experiment["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=max_workers,
        **kwargs,
    )
    return experiment, loaded, experiments_root


def test_max_workers_one_preserves_sequential_execution(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 3)
    selected = _selected(dataset_root, 3)
    completions = ConcurrentCompletions(delay_for=lambda kwargs: 0.05)
    _run(tmp_path, selected, ConcurrentClient(completions), 1)
    assert completions.max_active == 1
    assert len(completions.calls) == 3


def test_configured_concurrency_is_achieved_and_bounded(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 6)
    selected = _selected(dataset_root, 6)
    completions = ConcurrentCompletions()
    completions.release.clear()
    holder = {}

    def run() -> None:
        holder["result"] = _run(tmp_path, selected, ConcurrentClient(completions), 3)

    thread = threading.Thread(target=run)
    thread.start()
    assert completions.started.wait(timeout=2)
    deadline = time.time() + 2
    while completions.max_active < 3 and time.time() < deadline:
        time.sleep(0.01)
    assert completions.max_active == 3
    assert completions.active <= 3
    completions.release.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    experiment, loaded, _ = holder["result"]
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    assert len(records) == 6
    assert loaded["config"]["max_workers"] == 3
    assert completions.max_active <= 3


def test_fast_and_slow_observations_complete_out_of_order(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 3)
    selected = _selected(dataset_root, 3)
    first_started = threading.Event()
    release_first = threading.Event()

    class OrderedCompletions(ConcurrentCompletions):
        def create(self, **kwargs):
            prompt = kwargs["messages"][0]["content"][0]["text"]
            if "Estimate value 0." in prompt:
                first_started.set()
                release_first.wait(timeout=2)
            return super().create(**kwargs)

    completions = OrderedCompletions()
    holder = {}

    def run() -> None:
        holder["result"] = _run(tmp_path, selected, ConcurrentClient(completions), 3)

    thread = threading.Thread(target=run)
    thread.start()
    assert first_started.wait(timeout=2)
    deadline = time.time() + 2
    while completions.active < 2 and time.time() < deadline:
        time.sleep(0.01)
    release_first.set()
    thread.join(timeout=5)
    experiment, _, _ = holder["result"]
    records = [
        record
        for record in load_jsonl_records(experiment["path"] / "results.jsonl")
        if record.get("response_status") != "in_flight"
    ]
    finished_ids = [record["observation_id"] for record in records]
    assert finished_ids[0] != selected[0]["observation_id"]
    assert set(finished_ids) == {item["observation_id"] for item in selected}


def test_every_observation_is_persisted_once_without_corrupting_jsonl(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 6)
    selected = _selected(dataset_root, 6)
    completions = ConcurrentCompletions(delay_for=lambda kwargs: 0.02)
    experiment, _, _ = _run(tmp_path, selected, ConcurrentClient(completions), 3)
    raw_records = load_jsonl_records(experiment["path"] / "results.jsonl")
    completed = unique_prediction_records(raw_records)
    result_ids = [record["result_id"] for record in raw_records]
    assert len(result_ids) == len(set(result_ids))
    assert len(completed) == 6
    assert {record["observation_id"] for record in completed} == {
        item["observation_id"] for item in selected
    }
    for line in (experiment["path"] / "results.jsonl").read_text(encoding="utf-8").splitlines():
        json.loads(line)


def test_reuse_avoids_api_calls_and_max_workers_does_not_invalidate(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 2)
    selected = _selected(dataset_root, 2)
    first_client = ConcurrentClient(ConcurrentCompletions())
    first, _, experiments_root = _run(tmp_path, selected, first_client, 1)
    reused = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=5,
    )
    reuse_client = ConcurrentClient(ConcurrentCompletions())
    run_experiment(
        reused["path"],
        selected,
        client=reuse_client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=5,
    )
    records = unique_prediction_records(load_jsonl_records(reused["path"] / "results.jsonl"))
    assert reuse_client.chat.completions.calls == []
    assert all(record["reused"] for record in records)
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
    original = load_jsonl_records(first["path"] / "results.jsonl")
    original_hash = next(
        record["input_hash"] for record in original if record.get("response_status") != "in_flight"
    )
    assert fingerprint == original_hash
    plan = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        cache_path=tmp_path / "token_estimates.json",
    )
    assert plan["reusable"] == 2
    row = efficiency_row(
        {
            "experiment_id": reused["experiment_id"],
            "config": reused["config"],
            "records": load_jsonl_records(reused["path"] / "results.jsonl"),
        }
    )
    assert row["actual_llm_calls"] == 0
    assert row["incremental_estimated_cost_usd"] == 0.0


def test_single_worker_failure_preserves_other_results(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 3)
    selected = _selected(dataset_root, 3)

    def error_for(kwargs, call_number):
        prompt = kwargs["messages"][0]["content"][0]["text"]
        if "Estimate value 1." in prompt:
            return RuntimeError("invalid_request")
        return None

    completions = ConcurrentCompletions(error_for=error_for)
    experiment, loaded, _ = _run(tmp_path, selected, ConcurrentClient(completions), 3)
    records = {
        record["observation_id"]: record
        for record in unique_prediction_records(
            load_jsonl_records(experiment["path"] / "results.jsonl")
        )
    }
    assert records[selected[0]["observation_id"]]["response_status"] == "correct"
    assert records[selected[1]["observation_id"]]["response_status"] == "api_failure"
    assert records[selected[1]["observation_id"]]["input_hash"]
    assert records[selected[2]["observation_id"]]["response_status"] == "correct"
    assert loaded["config"]["status"] == "completed"


def test_rate_limit_retries_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from inference import run_model_request

    sleeps = []
    limiter = RateLimiter(sleeper=lambda seconds: sleeps.append(seconds))
    calls = {"count": 0}

    class Completions:
        def create(self, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("RateLimitError 429 slow_down")
            return SimpleNamespace(
                id="req_ok",
                model=kwargs["model"],
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer": "B"}'))],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=4,
                    total_tokens=14,
                    prompt_tokens_details=None,
                    completion_tokens_details=None,
                ),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    result = run_model_request(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": "hello"}],
        metadata={},
        client=client,
        enable_tracing=False,
        rate_limiter=limiter,
    )
    assert result["ok"] is True
    assert calls["count"] == 2
    assert sleeps


def test_quota_exhaustion_stops_further_scheduling(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 4)
    selected = _selected(dataset_root, 4)

    def error_for(kwargs, call_number):
        return RuntimeError("insufficient_quota")

    completions = ConcurrentCompletions(error_for=error_for)
    experiment, loaded, _ = _run(tmp_path, selected, ConcurrentClient(completions), 1)
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    assert len(completions.calls) == 1
    assert records[0]["response_status"] == "api_failure"
    assert loaded["config"]["status"] == "stopped"


def test_ambiguous_timeout_is_not_automatically_repeated(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 1)
    selected = _selected(dataset_root, 1)
    first_client = ConcurrentClient(
        ConcurrentCompletions(error_for=lambda kwargs, call_number: TimeoutError("timeout"))
    )
    first, _, experiments_root = _run(tmp_path, selected, first_client, 1)
    continued = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=2,
    )
    retry_client = ConcurrentClient(ConcurrentCompletions())
    run_experiment(
        continued["path"],
        selected,
        client=retry_client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=2,
    )
    records = unique_prediction_records(load_jsonl_records(continued["path"] / "results.jsonl"))
    assert retry_client.chat.completions.calls == []
    assert records[0]["response_status"] == "ambiguous"
    first_records = unique_prediction_records(load_jsonl_records(first["path"] / "results.jsonl"))
    assert first_records[0]["response_status"] == "api_failure"


def test_timeout_remains_ambiguous(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 1)
    selected = _selected(dataset_root, 1)
    first_client = ConcurrentClient(
        ConcurrentCompletions(error_for=lambda kwargs, call_number: TimeoutError("timeout"))
    )
    first, _, experiments_root = _run(tmp_path, selected, first_client, 1)
    plan = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        cache_path=tmp_path / "token_estimates.json",
    )
    records = unique_prediction_records(load_jsonl_records(first["path"] / "results.jsonl"))
    assert records[0]["response_status"] == "api_failure"
    assert "timeout" in (records[0].get("error") or "").lower()
    assert plan["ambiguous"] == 1
    assert plan["new_requests"] == 0
    assert first_client.chat.completions.calls


def test_execution_lock_prevents_duplicate_launch_and_releases_after_failure(
    tmp_path: Path,
) -> None:
    experiments_root = tmp_path / "experiments"
    experiments_root.mkdir()
    lock_path = acquire_global_lock(experiments_root)
    with pytest.raises(ExperimentLockError):
        acquire_global_lock(experiments_root)
    release_lock(lock_path)

    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 1)
    selected = _selected(dataset_root, 1)
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )

    def boom(path, record):
        raise PersistenceError("disk full")

    monkey_path = experiment["path"]
    original = run_experiment.__globals__["persist_result"]
    run_experiment.__globals__["persist_result"] = boom
    try:
        with pytest.raises(PersistenceError):
            run_experiment(
                monkey_path,
                selected,
                client=ConcurrentClient(ConcurrentCompletions()),
                enable_tracing=False,
                experiments_root=experiments_root,
                max_workers=1,
            )
    finally:
        run_experiment.__globals__["persist_result"] = original
    acquire_global_lock(experiments_root)
    release_lock(experiments_root / ".execution.lock")
    assert not (experiments_root / ".execution.lock").exists()


def test_interrupted_execution_preserves_completed_predictions(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 3)
    selected = _selected(dataset_root, 3)
    experiments_root = tmp_path / "experiments"
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )

    def stop_after_first(update: dict) -> None:
        if update["completed"] >= 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_experiment(
            experiment["path"],
            selected,
            client=ConcurrentClient(ConcurrentCompletions()),
            enable_tracing=False,
            experiments_root=experiments_root,
            max_workers=1,
            progress_callback=stop_after_first,
        )
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    assert len(records) == 1
    assert not (experiments_root / ".execution.lock").exists()

    continued = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=2,
    )
    continue_client = ConcurrentClient(ConcurrentCompletions())
    run_experiment(
        continued["path"],
        selected,
        client=continue_client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=2,
    )
    continued_records = unique_prediction_records(
        load_jsonl_records(continued["path"] / "results.jsonl")
    )
    reused = [record for record in continued_records if record.get("reused")]
    fresh = [record for record in continued_records if not record.get("reused")]
    assert len(reused) >= 1
    assert len(continue_client.chat.completions.calls) == len(fresh)


def test_progress_counters_and_costs_remain_correct(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 3)
    selected = _selected(dataset_root, 3)
    updates = []
    experiments_root = tmp_path / "experiments"
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=2,
    )
    run_experiment(
        experiment["path"],
        selected,
        client=ConcurrentClient(ConcurrentCompletions()),
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=2,
        progress_callback=updates.append,
    )
    assert updates[-1]["completed"] == 3
    assert updates[-1]["correct"] == 3
    assert updates[-1]["reused"] == 0
    assert updates[-1]["estimated_cost_usd"] > 0
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    assert sum(record["input_tokens"] for record in records) == updates[-1]["input_tokens"]


def test_concurrent_trace_metadata_stays_isolated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 3)
    selected = _selected(dataset_root, 3)
    seen = []
    lock = threading.Lock()
    local = threading.local()

    class FakeSpan:
        def __init__(self, metadata):
            self.metadata = metadata

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeLangfuse:
        def start_as_current_observation(self, **kwargs):
            metadata = dict(kwargs.get("metadata") or {})
            local.observation_id = metadata.get("observation_id")
            with lock:
                seen.append(metadata.get("observation_id"))
            return FakeSpan(metadata)

        def get_current_trace_id(self):
            return f"trace-{local.observation_id}"

        def flush(self):
            return None

    class FakePropagate:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("langfuse.get_client", lambda: FakeLangfuse())
    monkeypatch.setattr("langfuse.propagate_attributes", lambda **kwargs: FakePropagate())
    completions = ConcurrentCompletions(delay_for=lambda kwargs: 0.02)
    experiments_root = tmp_path / "experiments"
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=3,
    )
    run_experiment(
        experiment["path"],
        selected,
        client=ConcurrentClient(completions),
        enable_tracing=True,
        experiments_root=experiments_root,
        max_workers=3,
    )
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    trace_ids = [record["langfuse_trace_id"] for record in records]
    observation_ids = [record["observation_id"] for record in records]
    assert len(set(trace_ids)) == 3
    assert set(seen) == set(observation_ids)
    for record in records:
        assert record["langfuse_trace_id"] == f"trace-{record['observation_id']}"
        assert record["experiment_id"] == experiment["experiment_id"]


def test_reuse_enabled_first_run_does_not_treat_own_in_flight_as_ambiguous(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "dataset"
    _write_dataset(dataset_root, 2)
    selected = _selected(dataset_root, 2)
    client = ConcurrentClient(ConcurrentCompletions())
    experiment, _, _ = _run(tmp_path, selected, client, 2, reuse_existing=True)
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    assert len(client.chat.completions.calls) == 2
    assert all(record["response_status"] == "correct" for record in records)
    raw = load_jsonl_records(experiment["path"] / "results.jsonl")
    in_flight = [record for record in raw if record.get("response_status") == "in_flight"]
    completed = [record for record in raw if record.get("response_status") != "in_flight"]
    assert in_flight
    assert all(record.get("input_hash") for record in in_flight)
    assert {record["observation_id"] for record in in_flight} == {
        record["observation_id"] for record in completed
    }


def test_production_in_flight_record_is_ambiguous_after_interruption(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root, 1)
    selected = _selected(dataset_root, 1)
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    completions = ConcurrentCompletions()
    completions.release.clear()
    client = ConcurrentClient(completions)
    thread = threading.Thread(
        target=run_experiment,
        kwargs={
            "experiment_dir": experiment["path"],
            "selected": selected,
            "client": client,
            "enable_tracing": False,
            "experiments_root": experiments_root,
            "max_workers": 1,
        },
    )
    thread.start()
    assert completions.started.wait(timeout=5)
    deadline = time.time() + 5
    raw = []
    while time.time() < deadline:
        raw = load_jsonl_records(experiment["path"] / "results.jsonl")
        if any(record.get("response_status") == "in_flight" for record in raw):
            break
        time.sleep(0.01)
    in_flight = [record for record in raw if record.get("response_status") == "in_flight"]
    assert in_flight
    assert in_flight[0]["input_hash"]
    leftover_root = tmp_path / "leftover"
    shutil.copytree(experiments_root, leftover_root)
    for lock_path in leftover_root.rglob(".execution.lock"):
        lock_path.unlink()
    completions.release.set()
    thread.join(timeout=5)
    assert not thread.is_alive()

    plan = plan_experiment(
        selected,
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        experiments_root=leftover_root,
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
        experiments_root=leftover_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    continue_client = ConcurrentClient(ConcurrentCompletions())
    run_experiment(
        continued["path"],
        selected,
        client=continue_client,
        enable_tracing=False,
        experiments_root=leftover_root,
        max_workers=1,
    )
    records = unique_prediction_records(load_jsonl_records(continued["path"] / "results.jsonl"))
    assert continue_client.chat.completions.calls == []
    assert records[0]["response_status"] == "ambiguous"


def test_missing_input_is_not_counted_as_inferred(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root, 1)
    selected = _selected(dataset_root, 1)
    experiment = create_experiment(
        model="gpt-6-luna",
        configuration="visual",
        reuse_existing=False,
        selected=selected,
        filters={},
        experiments_root=experiments_root,
        dataset_root=dataset_root,
        max_workers=1,
    )
    updates = []
    client = ConcurrentClient(ConcurrentCompletions())
    run_experiment(
        experiment["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
        charts_root=tmp_path / "charts",
        max_workers=1,
        progress_callback=updates.append,
    )
    records = unique_prediction_records(load_jsonl_records(experiment["path"] / "results.jsonl"))
    assert records[0]["response_status"] == "missing_input"
    assert client.chat.completions.calls == []
    assert updates[-1]["inferred"] == 0
    assert updates[-1]["failed"] == 1


def _reap(pid: int) -> None:
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        return


def test_zombie_pid_is_treated_as_terminated() -> None:
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    try:
        deadline = time.time() + 2
        while time.time() < deadline and pid_is_running(pid):
            time.sleep(0.01)
        assert pid_is_running(pid) is False
    finally:
        _reap(pid)


def test_suspended_pid_is_treated_as_alive() -> None:
    pid = os.fork()
    if pid == 0:
        signal.pause()
        os._exit(0)
    try:
        os.kill(pid, signal.SIGSTOP)
        time.sleep(0.05)
        assert pid_is_running(pid) is True
    finally:
        os.kill(pid, signal.SIGCONT)
        os.kill(pid, signal.SIGTERM)
        _reap(pid)


def test_stale_lock_from_zombie_pid_is_recovered(tmp_path: Path) -> None:
    experiments_root = tmp_path / "experiments"
    experiments_root.mkdir()
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    try:
        deadline = time.time() + 2
        while time.time() < deadline and pid_is_running(pid):
            time.sleep(0.01)
        lock_path = experiments_root / ".execution.lock"
        lock_path.write_text(str(pid), encoding="utf-8")
        acquired = acquire_global_lock(experiments_root)
        assert acquired == lock_path
        release_lock(acquired)
    finally:
        _reap(pid)


def test_suspended_pid_keeps_existing_lock(tmp_path: Path) -> None:
    experiments_root = tmp_path / "experiments"
    experiments_root.mkdir()
    pid = os.fork()
    if pid == 0:
        signal.pause()
        os._exit(0)
    try:
        os.kill(pid, signal.SIGSTOP)
        time.sleep(0.05)
        lock_path = experiments_root / ".execution.lock"
        lock_path.write_text(str(pid), encoding="utf-8")
        with pytest.raises(ExperimentLockError):
            acquire_global_lock(experiments_root)
        assert lock_path.read_text(encoding="utf-8") == str(pid)
    finally:
        os.kill(pid, signal.SIGCONT)
        os.kill(pid, signal.SIGTERM)
        _reap(pid)


def test_rejected_launch_does_not_create_experiment_directory(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root, 1)
    selected = _selected(dataset_root, 1)
    experiments_root.mkdir()
    lock_path = acquire_global_lock(experiments_root)
    try:
        with pytest.raises(ExperimentLockError):
            launch_experiment(
                model="gpt-6-luna",
                configuration="numerical",
                reuse_existing=False,
                selected=selected,
                filters={},
                experiments_root=experiments_root,
                dataset_root=dataset_root,
                max_workers=1,
                client=ConcurrentClient(ConcurrentCompletions()),
                enable_tracing=False,
            )
        created = [path for path in experiments_root.iterdir() if path.is_dir()]
        assert created == []
    finally:
        release_lock(lock_path)


def test_launch_releases_lock_after_execution_error(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    experiments_root = tmp_path / "experiments"
    _write_dataset(dataset_root, 1)
    selected = _selected(dataset_root, 1)

    def boom(path, record):
        raise PersistenceError("disk full")

    original = run_experiment.__globals__["persist_result"]
    run_experiment.__globals__["persist_result"] = boom
    try:
        with pytest.raises(PersistenceError):
            launch_experiment(
                model="gpt-6-luna",
                configuration="numerical",
                reuse_existing=False,
                selected=selected,
                filters={},
                experiments_root=experiments_root,
                dataset_root=dataset_root,
                max_workers=1,
                client=ConcurrentClient(ConcurrentCompletions()),
                enable_tracing=False,
            )
    finally:
        run_experiment.__globals__["persist_result"] = original
    acquired = acquire_global_lock(experiments_root)
    release_lock(acquired)
    assert not (experiments_root / ".execution.lock").exists()
