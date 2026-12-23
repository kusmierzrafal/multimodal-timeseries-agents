"""Tests for paired modality complementarity and Oracle accuracy."""

from results import complementarity_metrics, modality_complementarity


def _experiment(
    experiment_id: str,
    configuration: str,
    records: list[dict],
    model: str = "gpt-6-luna",
    **config,
) -> dict:
    payload = {
        "model": model,
        "model_display_name": "GPT-6 Luna" if model == "gpt-6-luna" else "GPT-6.1 Terra",
        "configuration": configuration,
        "dataset_fingerprint": "dataset-a",
        "evaluation_version": "tsrbench-safe-json-v1",
        "inference_parameters": {"reasoning_effort": "low"},
    }
    payload.update(config)
    return {"experiment_id": experiment_id, "config": payload, "records": records}


def _record(
    observation: str,
    status: str,
    result_id: str,
    **overrides,
) -> dict:
    task, index = observation.split(":")
    record = {
        "result_id": result_id,
        "observation_id": observation,
        "task": task,
        "original_index": int(index),
        "perception_category": None,
        "response_status": status,
        "reused": False,
        "originating_result_id": None,
    }
    record.update(overrides)
    return record


def _four_observation_experiments() -> list[dict]:
    observations = [
        "numerical_reasoning:0000",
        "numerical_reasoning:0001",
        "numerical_reasoning:0002",
        "numerical_reasoning:0003",
    ]
    numerical_status = ["correct", "correct", "incorrect", "incorrect"]
    visual_status = ["correct", "incorrect", "correct", "incorrect"]
    multimodal_status = ["correct", "correct", "incorrect", "correct"]
    return [
        _experiment(
            "num",
            "numerical",
            [
                _record(observation, status, f"n{index}")
                for index, (observation, status) in enumerate(
                    zip(observations, numerical_status, strict=True)
                )
            ],
        ),
        _experiment(
            "vis",
            "visual",
            [
                _record(observation, status, f"v{index}")
                for index, (observation, status) in enumerate(
                    zip(observations, visual_status, strict=True)
                )
            ],
        ),
        _experiment(
            "multi",
            "multimodal",
            [
                _record(observation, status, f"m{index}")
                for index, (observation, status) in enumerate(
                    zip(observations, multimodal_status, strict=True)
                )
            ],
        ),
    ]


def test_four_observation_complementarity_metrics() -> None:
    analysis = modality_complementarity(_four_observation_experiments())
    row = analysis["overall_rows"][0]
    assert row["Common observations"] == 4
    assert row["Numerical (%)"] == 50.0
    assert row["Visual (%)"] == 50.0
    assert row["Both correct (%)"] == 25.0
    assert row["Numerical only (%)"] == 25.0
    assert row["Visual only (%)"] == 25.0
    assert row["Neither correct (%)"] == 25.0
    assert row["Oracle (%)"] == 75.0
    assert row["Multimodal (%)"] == 75.0
    assert row["Oracle gap (pp)"] == 0.0
    assert analysis["excluded"] == [{"model": "GPT-6 Luna", "excluded_observations": 0}]


def test_complementarity_mathematical_identities() -> None:
    metrics = complementarity_metrics(
        [
            (True, True, True),
            (True, False, True),
            (False, True, False),
            (False, False, True),
        ],
        include_multimodal=True,
    )
    partition = (
        metrics["both_correct"]
        + metrics["numerical_only"]
        + metrics["visual_only"]
        + metrics["neither_correct"]
    )
    assert partition == 1.0
    assert metrics["oracle"] == (
        metrics["both_correct"] + metrics["numerical_only"] + metrics["visual_only"]
    )
    assert metrics["oracle"] == metrics["numerical"] + metrics["visual"] - metrics["both_correct"]
    assert metrics["oracle"] == 1.0 - metrics["neither_correct"]
    assert metrics["oracle"] >= metrics["numerical"]
    assert metrics["oracle"] >= metrics["visual"]


def test_missing_multimodal_leaves_oracle_gap_unavailable() -> None:
    experiments = _four_observation_experiments()[:2]
    row = modality_complementarity(experiments)["overall_rows"][0]
    assert row["Common observations"] == 4
    assert row["Oracle (%)"] == 75.0
    assert row["Multimodal (%)"] is None
    assert row["Oracle gap (pp)"] is None


def test_different_observation_subsets_use_common_scored_ids() -> None:
    experiments = [
        _experiment(
            "num",
            "numerical",
            [
                _record("numerical_reasoning:0000", "correct", "n0"),
                _record("numerical_reasoning:0001", "incorrect", "n1"),
            ],
        ),
        _experiment(
            "vis",
            "visual",
            [
                _record("numerical_reasoning:0001", "correct", "v1"),
                _record("numerical_reasoning:0002", "correct", "v2"),
            ],
        ),
    ]
    analysis = modality_complementarity(experiments)
    row = analysis["overall_rows"][0]
    assert row["Common observations"] == 1
    assert row["Numerical (%)"] == 0.0
    assert row["Visual (%)"] == 100.0
    assert row["Oracle (%)"] == 100.0
    assert analysis["excluded"][0]["excluded_observations"] == 2


def test_different_models_are_not_paired() -> None:
    experiments = [
        _experiment(
            "num",
            "numerical",
            [_record("numerical_reasoning:0000", "incorrect", "n0")],
            model="gpt-6-luna",
        ),
        _experiment(
            "vis",
            "visual",
            [_record("numerical_reasoning:0000", "correct", "v0")],
            model="gpt-6.1-terra",
        ),
    ]
    analysis = modality_complementarity(experiments)
    assert analysis["overall_rows"] == []
    assert any("GPT-6 Luna" in message for message in analysis["messages"])
    assert any("GPT-6.1 Terra" in message for message in analysis["messages"])


def test_unordered_results_match_by_observation_identity() -> None:
    experiments = [
        _experiment(
            "num",
            "numerical",
            [
                _record("numerical_reasoning:0001", "correct", "n1"),
                _record("numerical_reasoning:0000", "incorrect", "n0"),
            ],
        ),
        _experiment(
            "vis",
            "visual",
            [
                _record("numerical_reasoning:0000", "correct", "v0"),
                _record("numerical_reasoning:0001", "incorrect", "v1"),
            ],
        ),
    ]
    row = modality_complementarity(experiments)["overall_rows"][0]
    assert row["Common observations"] == 2
    assert row["Numerical (%)"] == 50.0
    assert row["Visual (%)"] == 50.0
    assert row["Both correct (%)"] == 0.0
    assert row["Oracle (%)"] == 100.0


def test_reused_predictions_are_not_counted_twice() -> None:
    original = _record("numerical_reasoning:0000", "correct", "m-original")
    reused = _record(
        "numerical_reasoning:0000",
        "correct",
        "m-copy",
        reused=True,
        originating_result_id="m-original",
    )
    experiments = [
        _experiment(
            "num",
            "numerical",
            [_record("numerical_reasoning:0000", "incorrect", "n0")],
        ),
        _experiment(
            "vis",
            "visual",
            [_record("numerical_reasoning:0000", "correct", "v0")],
        ),
        _experiment("multi-a", "multimodal", [original]),
        _experiment("multi-b", "multimodal", [reused]),
    ]
    row = modality_complementarity(experiments)["overall_rows"][0]
    assert row["Common observations"] == 1
    assert row["Multimodal (%)"] == 100.0
    assert row["Oracle gap (pp)"] == 0.0


def test_conflicting_repeat_predictions_are_reported() -> None:
    experiments = [
        _experiment(
            "num-a",
            "numerical",
            [_record("numerical_reasoning:0000", "incorrect", "n-a")],
        ),
        _experiment(
            "num-b",
            "numerical",
            [_record("numerical_reasoning:0000", "correct", "n-b")],
        ),
        _experiment(
            "vis",
            "visual",
            [_record("numerical_reasoning:0000", "correct", "v0")],
        ),
    ]
    analysis = modality_complementarity(experiments)
    assert analysis["overall_rows"] == []
    assert analysis["conflicts"]
    assert "numerical_reasoning:0000" in analysis["conflicts"][0]


def test_invalid_failures_and_in_flight_are_excluded() -> None:
    experiments = [
        _experiment(
            "num",
            "numerical",
            [
                _record("numerical_reasoning:0000", "incorrect", "n0"),
                _record("numerical_reasoning:0001", "invalid", "n1"),
                _record("numerical_reasoning:0002", "api_failure", "n2"),
                _record("numerical_reasoning:0003", "in_flight", "n3"),
                _record("numerical_reasoning:0004", "correct", "n4"),
            ],
        ),
        _experiment(
            "vis",
            "visual",
            [
                _record("numerical_reasoning:0000", "correct", "v0"),
                _record("numerical_reasoning:0001", "correct", "v1"),
                _record("numerical_reasoning:0002", "correct", "v2"),
                _record("numerical_reasoning:0003", "correct", "v3"),
                _record("numerical_reasoning:0004", "correct", "v4"),
            ],
        ),
        _experiment(
            "multi",
            "multimodal",
            [
                _record("numerical_reasoning:0000", "correct", "m0"),
                _record("numerical_reasoning:0001", "correct", "m1"),
                _record("numerical_reasoning:0002", "correct", "m2"),
                _record("numerical_reasoning:0003", "correct", "m3"),
                _record("numerical_reasoning:0004", "invalid", "m4"),
            ],
        ),
    ]
    analysis = modality_complementarity(experiments)
    row = analysis["overall_rows"][0]
    assert row["Common observations"] == 1
    assert row["Numerical (%)"] == 0.0
    assert row["Visual (%)"] == 100.0
    assert row["Multimodal (%)"] == 100.0
    assert analysis["excluded"][0]["excluded_observations"] == 4


def test_negative_oracle_gap_is_not_clamped() -> None:
    experiments = _four_observation_experiments()
    experiments[2]["records"] = [
        _record(record["observation_id"], "correct", record["result_id"])
        for record in experiments[2]["records"]
    ]
    row = modality_complementarity(experiments)["overall_rows"][0]
    assert row["Oracle (%)"] == 75.0
    assert row["Multimodal (%)"] == 100.0
    assert row["Oracle gap (pp)"] == -25.0


def test_empty_selection_requires_numerical_and_visual() -> None:
    analysis = modality_complementarity([])
    assert analysis["overall_rows"] == []
    assert analysis["task_rows"] == []
    assert analysis["messages"]


def test_task_grouping_and_perception_subtask_mapping() -> None:
    experiments = [
        _experiment(
            "num",
            "numerical",
            [
                _record(
                    "perception:0000",
                    "correct",
                    "n0",
                    perception_category="Pattern Recognition",
                ),
                _record(
                    "perception:0001",
                    "incorrect",
                    "n1",
                    perception_category="Noise Understanding",
                ),
                _record("numerical_reasoning:0000", "correct", "n2"),
            ],
        ),
        _experiment(
            "vis",
            "visual",
            [
                _record(
                    "perception:0000",
                    "incorrect",
                    "v0",
                    perception_category="Pattern Recognition",
                ),
                _record(
                    "perception:0001",
                    "correct",
                    "v1",
                    perception_category="Noise Understanding",
                ),
                _record("numerical_reasoning:0000", "incorrect", "v2"),
            ],
        ),
    ]
    analysis = modality_complementarity(experiments)
    tasks = [row["Task"] for row in analysis["task_rows"]]
    assert tasks == [
        "Pattern Recognition",
        "Noise Understanding",
        "Anolmaly Detection",
        "Similarity Analysis",
        "Etiological reasoning",
        "Causal reasoning",
        "Abductive reasoning",
        "Temporal relation reasoning",
        "Numerical reasoning",
        "Deductive reasoning",
        "Inductive reasoning",
        "Time series forecasting",
        "Event prediction",
        "Qualitative decision",
        "Quantitative decision",
    ]
    by_task = {row["Task"]: row for row in analysis["task_rows"]}
    assert by_task["Pattern Recognition"]["Common observations"] == 1
    assert by_task["Pattern Recognition"]["Numerical only (%)"] == 100.0
    assert by_task["Noise Understanding"]["Visual only (%)"] == 100.0
    assert by_task["Numerical reasoning"]["Oracle (%)"] == 100.0
    assert by_task["Anolmaly Detection"]["Common observations"] == 0
    assert by_task["Anolmaly Detection"]["Oracle (%)"] is None
    assert analysis["overall_rows"][0]["Common observations"] == 3
