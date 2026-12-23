"""Mocked end-to-end experiment using existing dataset observations."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import (
    create_experiment,
    observation_from_selection,
    run_experiment,
)
from results import list_experiments, load_jsonl_records, unique_prediction_records
from tsrbench import missing_task_files


class FakeCompletions:
    def __init__(self) -> None:
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            id=f"req_{len(self.calls)}",
            model=kwargs["model"],
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"reasoning": "mocked", "answer": "A"}')
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=5,
                total_tokens=17,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
        )


class FakeClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions())


@pytest.mark.skipif(bool(missing_task_files()), reason="TSRBench dataset is not available")
def test_mocked_end_to_end_reuse_fresh_and_interrupted_continuation(tmp_path: Path) -> None:
    experiments_root = tmp_path / "experiments"
    selected = [
        observation_from_selection("numerical_reasoning", 0),
        observation_from_selection("perception", 0),
    ]
    first = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={"category": "All", "task": "All", "domain": "All"},
        experiments_root=experiments_root,
        max_workers=1,
    )
    client = FakeClient()
    run_experiment(
        first["path"],
        selected[:1],
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=1,
    )
    continued = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={"category": "All", "task": "All", "domain": "All"},
        experiments_root=experiments_root,
        max_workers=1,
    )
    run_experiment(
        continued["path"],
        selected,
        client=client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=1,
    )
    records = unique_prediction_records(load_jsonl_records(continued["path"] / "results.jsonl"))
    assert len(records) == 2
    assert len(client.chat.completions.calls) == 2
    assert records[0]["reused"] is True
    assert records[1]["reused"] is False
    assert list_experiments(experiments_root)

    reused = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=True,
        selected=selected,
        filters={"category": "All", "task": "All", "domain": "All"},
        experiments_root=experiments_root,
        max_workers=1,
    )
    reuse_client = FakeClient()
    run_experiment(
        reused["path"],
        selected,
        client=reuse_client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=1,
    )
    reused_records = unique_prediction_records(load_jsonl_records(reused["path"] / "results.jsonl"))
    assert reuse_client.chat.completions.calls == []
    assert all(record["reused"] for record in reused_records)

    fresh = create_experiment(
        model="gpt-6-luna",
        configuration="numerical",
        reuse_existing=False,
        selected=selected,
        filters={"category": "All", "task": "All", "domain": "All"},
        experiments_root=experiments_root,
        max_workers=1,
    )
    fresh_client = FakeClient()
    run_experiment(
        fresh["path"],
        selected,
        client=fresh_client,
        enable_tracing=False,
        experiments_root=experiments_root,
        max_workers=1,
    )
    assert len(fresh_client.chat.completions.calls) == 2
    assert tmp_path in first["path"].parents or first["path"].is_relative_to(tmp_path)
