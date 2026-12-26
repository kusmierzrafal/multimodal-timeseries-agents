"""Tests for thesis result export and exact statistical calculations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from export_results import (
    EXPORT_FILES,
    ExportError,
    exact_mcnemar_p_value,
    export_results,
    holm_adjusted_p_values,
)


def _write_experiment(
    root: Path,
    experiment_id: str,
    configuration: str,
    records: list[dict],
    **config,
) -> None:
    directory = root / experiment_id
    directory.mkdir(parents=True)
    payload = {
        "experiment_id": experiment_id,
        "created_at": "2026-12-26T10:00:00Z",
        "model": "gpt-6-luna",
        "model_display_name": "GPT-6 Luna",
        "configuration": configuration,
        "inference_parameters": {"reasoning_effort": "low"},
        "selected_observation_ids": [record["observation_id"] for record in records],
        "dataset_fingerprint": "dataset-a",
        "git_commit": "abc123",
        "working_tree_dirty": False,
        "input_preparation_version": "numerical-visual-multimodal-v2",
        "evaluation_version": "tsrbench-safe-json-v1",
        "max_workers": 2,
        "status": "completed",
    }
    payload.update(config)
    (directory / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    with (directory / "results.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")


def _record(
    observation_id: str,
    status: str,
    predicted: str | None,
    *,
    result_id: str,
    reused: bool = False,
    **overrides,
) -> dict:
    task, index = observation_id.split(":")
    record = {
        "result_id": result_id,
        "observation_id": observation_id,
        "task": task,
        "original_index": int(index),
        "category": "Perception" if task == "perception" else "Reasoning",
        "perception_category": "Pattern Recognition" if task == "perception" else None,
        "response_status": status,
        "predicted_answer": predicted,
        "reused": reused,
        "model_requested": "gpt-6-luna",
        "model_returned": "gpt-6-luna",
        "input_tokens": 100,
        "cached_input_tokens": 0,
        "cache_write_tokens": 80,
        "output_tokens": 20,
        "reasoning_tokens": 10,
        "latency_seconds": 1.5,
        "timestamp": "2026-12-26T10:00:01Z",
        "originating_experiment_id": "pilot-1" if reused else None,
        "originating_result_id": "origin-1" if reused else None,
    }
    record.update(overrides)
    return record


def _configuration_records(configuration: str) -> list[dict]:
    scored = {
        "numerical": [
            ("perception:0000", "correct", "A"),
            ("numerical_reasoning:0000", "correct", "A"),
            ("numerical_reasoning:0001", "incorrect", "B"),
            ("numerical_reasoning:0002", "incorrect", "C"),
        ],
        "visual": [
            ("perception:0000", "correct", "A"),
            ("numerical_reasoning:0000", "incorrect", "B"),
            ("numerical_reasoning:0001", "correct", "A"),
            ("numerical_reasoning:0002", "incorrect", "D"),
        ],
        "multimodal": [
            ("perception:0000", "correct", "A"),
            ("numerical_reasoning:0000", "correct", "A"),
            ("numerical_reasoning:0001", "incorrect", "B"),
            ("numerical_reasoning:0002", "correct", "A"),
        ],
    }
    records = [
        _record(
            observation_id,
            status,
            predicted,
            result_id=f"{configuration}-{index}",
            reused=index == 0,
        )
        for index, (observation_id, status, predicted) in enumerate(scored[configuration])
    ]
    if configuration == "numerical":
        records.append(
            _record(
                "numerical_reasoning:0003",
                "api_failure",
                None,
                result_id="numerical-fail",
                input_tokens=None,
                output_tokens=None,
            )
        )
        records.append(
            _record(
                "numerical_reasoning:0004",
                "invalid",
                None,
                result_id="numerical-invalid",
            )
        )
    else:
        records.append(
            _record(
                "numerical_reasoning:0003",
                "correct",
                "A",
                result_id=f"{configuration}-failobs",
            )
        )
        records.append(
            _record(
                "numerical_reasoning:0004",
                "correct",
                "A",
                result_id=f"{configuration}-invalidobs",
            )
        )
    return records


def _write_baselines(root: Path, **config) -> list[str]:
    ids = []
    for configuration in ("numerical", "visual", "multimodal"):
        experiment_id = f"exp-{configuration}"
        _write_experiment(
            root,
            experiment_id,
            configuration,
            _configuration_records(configuration),
            **config,
        )
        ids.append(experiment_id)
    return ids


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_exact_mcnemar_reference_values() -> None:
    assert exact_mcnemar_p_value(0, 0) == 1.0
    assert exact_mcnemar_p_value(5, 0) == pytest.approx(0.0625)
    assert exact_mcnemar_p_value(8, 2) == pytest.approx(0.109375)
    assert exact_mcnemar_p_value(1, 0) == pytest.approx(1.0)


def test_holm_correction_reference_values() -> None:
    adjusted = holm_adjusted_p_values([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjusted_p_values([]) == []


def test_missing_and_incompatible_experiments(tmp_path: Path) -> None:
    ids = _write_baselines(tmp_path)
    with pytest.raises(ExportError, match="Missing experiments"):
        export_results(["missing-exp"], tmp_path / "out", experiments_root=tmp_path)

    _write_experiment(
        tmp_path,
        "exp-visual-other",
        "visual",
        [_record("numerical_reasoning:0000", "correct", "A", result_id="other-visual")],
        dataset_fingerprint="dataset-b",
    )
    with pytest.raises(ExportError, match="incompatible"):
        export_results(
            [ids[0], "exp-visual-other", ids[2]],
            tmp_path / "out",
            experiments_root=tmp_path,
        )


def test_duplicate_latest_record_and_reuse(tmp_path: Path) -> None:
    ids = _write_baselines(tmp_path)
    duplicate = _record(
        "numerical_reasoning:0001",
        "correct",
        "A",
        result_id="later-duplicate",
    )
    with (tmp_path / ids[0] / "results.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"response_status": "in_flight", "observation_id": "x"}) + "\n")
        file.write(json.dumps(duplicate) + "\n")

    output = tmp_path / "out"
    export_results(ids, output, experiments_root=tmp_path)
    performance = _read_csv(output / "performance.csv")
    numerical = next(
        row
        for row in performance
        if row["scope"] == "configuration"
        and row["configuration"] == "numerical"
        and row["level"] == "overall"
    )
    assert numerical["correct"] == "3"
    efficiency = next(
        row for row in _read_csv(output / "efficiency.csv") if row["configuration"] == "numerical"
    )
    assert efficiency["reused_predictions"] == "1"
    assert int(efficiency["actual_model_calls"]) == int(efficiency["selected"]) - 1


def test_export_paired_metrics_units_and_determinism(tmp_path: Path) -> None:
    ids = _write_baselines(tmp_path)
    first = tmp_path / "out-a"
    second = tmp_path / "out-b"
    export_results(ids, first, experiments_root=tmp_path)
    export_results(ids, second, experiments_root=tmp_path)

    for name in EXPORT_FILES:
        if name == "metadata.json":
            continue
        assert (first / name).read_text(encoding="utf-8") == (second / name).read_text(
            encoding="utf-8"
        )
    metadata_a = json.loads((first / "metadata.json").read_text(encoding="utf-8"))
    metadata_b = json.loads((second / "metadata.json").read_text(encoding="utf-8"))
    for key in ("exported_at", "export_git_commit", "export_working_tree_dirty"):
        metadata_a.pop(key)
        metadata_b.pop(key)
    assert metadata_a == metadata_b

    performance = _read_csv(first / "performance.csv")
    numerical = next(
        row
        for row in performance
        if row["scope"] == "configuration"
        and row["configuration"] == "numerical"
        and row["name"] == "Overall"
    )
    assert numerical["selected"] == "6"
    assert numerical["scored"] == "4"
    assert numerical["correct"] == "2"
    assert numerical["invalid"] == "1"
    assert numerical["technical_failures"] == "1"
    assert float(numerical["coverage"]) == pytest.approx(4 / 6)
    assert float(numerical["benchmark_accuracy"]) == pytest.approx(0.5)
    assert float(numerical["strict_accuracy"]) == pytest.approx(2 / 5)
    assert 0 <= float(numerical["benchmark_accuracy"]) <= 1

    common = next(
        row
        for row in performance
        if row["scope"] == "common"
        and row["configuration"] == "numerical"
        and row["name"] == "Overall"
    )
    assert common["selected"] == "6"
    assert common["scored"] == "4"
    assert common["coverage"] == numerical["coverage"]

    complementarity = _read_csv(first / "complementarity.csv")
    overall = next(row for row in complementarity if row["scope"] == "overall")
    assert overall["common_observations"] == "4"
    both = int(overall["both_numerical_visual_correct"])
    numerical_only = int(overall["numerical_only_correct"])
    visual_only = int(overall["visual_only_correct"])
    neither = int(overall["neither_numerical_visual_correct"])
    oracle = int(overall["numerical_visual_oracle_correct"])
    three_way = int(overall["three_way_oracle_correct"])
    assert both + numerical_only + visual_only + neither == 4
    assert oracle == both + numerical_only + visual_only
    assert three_way >= oracle
    assert (
        int(overall["numerical_visual_agreement"]) + int(overall["numerical_visual_disagreement"])
        == 4
    )
    assert overall["excluded_observations"] == "2"
    assert overall["numerical_visual_agreement"] == "1"
    assert overall["numerical_visual_disagreement"] == "3"

    patterns = _read_csv(first / "correctness_patterns.csv")
    overall_patterns = [row for row in patterns if row["scope"] == "overall"]
    assert len(overall_patterns) == 8
    assert sum(int(row["count"]) for row in overall_patterns) == 4
    counts = {
        (
            row["numerical_correct"],
            row["visual_correct"],
            row["multimodal_correct"],
        ): int(row["count"])
        for row in overall_patterns
    }
    assert counts[("1", "1", "1")] == 1
    assert counts[("1", "0", "1")] == 1
    assert counts[("0", "1", "0")] == 1
    assert counts[("0", "0", "1")] == 1
    assert counts[("0", "0", "0")] == 0

    published = _read_csv(first / "published_reference.csv")
    assert published[0]["source"] == "published_reference"
    assert 0 <= float(published[0]["Overall"]) <= 1

    metadata = json.loads((first / "metadata.json").read_text(encoding="utf-8"))
    excluded_ids = {item["observation_id"] for item in metadata["excluded_observations"]}
    assert excluded_ids == {"numerical_reasoning:0003", "numerical_reasoning:0004"}
    dumped = json.dumps(metadata)
    assert "langfuse" not in dumped.lower()
    assert "/Users/" not in dumped
    assert metadata["units"]["accuracy"] == "fraction between 0 and 1"


def test_incomplete_selection_is_rejected(tmp_path: Path) -> None:
    ids = _write_baselines(tmp_path)
    with pytest.raises(ExportError, match="Missing"):
        export_results(ids[:2], tmp_path / "out", experiments_root=tmp_path)


def test_task_excluded_observations_use_task_mapping(tmp_path: Path) -> None:
    ids = []
    extra = {
        "numerical": _record(
            "perception:0001",
            "api_failure",
            None,
            result_id="numerical-perception-fail",
            input_tokens=None,
            output_tokens=None,
        ),
        "visual": _record(
            "perception:0001",
            "correct",
            "A",
            result_id="visual-perception-failobs",
        ),
        "multimodal": _record(
            "perception:0001",
            "correct",
            "A",
            result_id="multimodal-perception-failobs",
        ),
    }
    extra["numerical"]["perception_category"] = "Noise Understanding"
    extra["visual"]["perception_category"] = "Noise Understanding"
    extra["multimodal"]["perception_category"] = "Noise Understanding"
    for configuration in ("numerical", "visual", "multimodal"):
        experiment_id = f"exp-{configuration}"
        records = _configuration_records(configuration)
        records.append(extra[configuration])
        _write_experiment(tmp_path, experiment_id, configuration, records)
        ids.append(experiment_id)

    output = tmp_path / "out"
    export_results(ids, output, experiments_root=tmp_path)
    complementarity = {row["task"]: row for row in _read_csv(output / "complementarity.csv")}
    assert complementarity["Overall"]["excluded_observations"] == "3"
    assert complementarity["NR"]["excluded_observations"] == "2"
    assert complementarity["NU"]["excluded_observations"] == "1"
    assert complementarity["PR"]["excluded_observations"] == "0"
    for task, row in complementarity.items():
        if task not in {"Overall", "NR", "NU"}:
            assert row["excluded_observations"] == "0"
