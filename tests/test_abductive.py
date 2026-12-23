"""Tests for corrected abductive Numerical and Multimodal alignment."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from experiments import INPUT_PREPARATION_VERSION, token_cache_key
from inference import input_fingerprint
from tsrbench import (
    AFTER_CRITICAL_EVENT_LABEL,
    chart_path_for_task,
    format_abductive_win_probability_table,
    load_chart_jpeg,
    load_task,
    prepare_multimodal_input,
    prepare_numerical_input,
    prepare_visual_input,
)

DATASET_ROOT = Path("data/raw/tsrbench")
CHARTS_ROOT = Path("data/charts")


def _record(**overrides) -> dict:
    record = {
        "game_filename": "game.csv",
        "multiple_choice_question": {
            "question": "What happened?",
            "choices": ["dunk", "timeout"],
            "answer": "A",
        },
        "critical_moment": {"after": {"score": "5 - 4", "time": "9:40-1st"}},
        "context": {
            "history_events": ["tipoff", "shot"],
            "history_times": ["12:00-1st", "11:40-1st"],
            "future_events": ["rebound", "foul"],
            "future_times": ["9:27-1st", "9:11-1st"],
        },
        "numerical_time_series": {
            "Team A_Score": {"history": [0, 0], "future": [5, 5, 5]},
            "Team B_Score": {"history": [0, 2], "future": [4, 4, 4]},
            "wp_Team A": {"history": [0.500, 0.410], "future": [0.620, 0.610, 0.580]},
            "wp_Team B": {"history": [0.500, 0.590], "future": [0.380, 0.390, 0.420]},
        },
    }
    record.update(overrides)
    return record


def _table_rows(prompt: str) -> list[str]:
    rows = []
    in_table = False
    for line in prompt.splitlines():
        if line.startswith("Time | Team A Win Prob"):
            in_table = True
            continue
        if in_table:
            if not line.strip() or line.startswith("--- "):
                break
            if set(line) <= {"-"}:
                continue
            rows.append(line)
    return rows


def test_history_boundary_and_future_alignment() -> None:
    record = _record()
    table = format_abductive_win_probability_table(record)
    rows = _table_rows(table)
    assert rows == [
        "12:00-1st | 0.500 | 0.500",
        "11:40-1st | 0.410 | 0.590",
        "After critical event | 0.620 | 0.380",
        "9:27-1st | 0.610 | 0.390",
        "9:11-1st | 0.580 | 0.420",
    ]
    numerical = prepare_numerical_input(record, "abductive_reasoning")
    multimodal = prepare_multimodal_input(record, "abductive_reasoning", generate_chart=False)
    assert _table_rows(numerical["prompt"]) == rows
    assert _table_rows(multimodal["prompt"]) == rows
    assert AFTER_CRITICAL_EVENT_LABEL == "After critical event"


def test_final_probability_observation_is_preserved() -> None:
    record = _record()
    prompt = prepare_numerical_input(record, "abductive_reasoning")["prompt"]
    assert "9:11-1st | 0.580 | 0.420" in prompt
    values = []
    for row in _table_rows(prompt):
        _, team_a, team_b = [part.strip() for part in row.split("|")]
        values.append((team_a, team_b))
    assert values == [
        ("0.500", "0.500"),
        ("0.410", "0.590"),
        ("0.620", "0.380"),
        ("0.610", "0.390"),
        ("0.580", "0.420"),
    ]


def test_empty_future_timestamps_keep_boundary_row() -> None:
    record = _record()
    record["context"]["future_events"] = []
    record["context"]["future_times"] = []
    record["numerical_time_series"]["wp_Team A"]["future"] = [1.0]
    record["numerical_time_series"]["wp_Team B"]["future"] = [0.0]
    record["numerical_time_series"]["Team A_Score"]["future"] = [5]
    record["numerical_time_series"]["Team B_Score"]["future"] = [4]
    rows = _table_rows(format_abductive_win_probability_table(record))
    assert rows[-1] == "After critical event | 1.000 | 0.000"
    assert len(rows) == 3
    assert rows.count("After critical event | 1.000 | 0.000") == 1


def test_mismatched_sequences_raise_with_observation_identity() -> None:
    record = _record()
    record["numerical_time_series"]["wp_Team A"]["future"] = [0.620, 0.610]
    with pytest.raises(ValueError, match="game.csv"):
        format_abductive_win_probability_table(record)


def test_ground_truth_fields_do_not_affect_prepared_inputs() -> None:
    record = _record()
    changed = json.loads(json.dumps(record))
    changed["multiple_choice_question"]["answer"] = "B"
    changed["critical_moment"] = {"after": {"score": "0 - 0", "time": "0:00-4th"}}
    numerical = prepare_numerical_input(record, "abductive_reasoning")
    numerical_changed = prepare_numerical_input(changed, "abductive_reasoning")
    visual = prepare_visual_input(record, "abductive_reasoning", generate_chart=True)
    visual_changed = prepare_visual_input(changed, "abductive_reasoning", generate_chart=True)
    multimodal = prepare_multimodal_input(record, "abductive_reasoning")
    multimodal_changed = prepare_multimodal_input(changed, "abductive_reasoning")
    assert numerical["prompt"] == numerical_changed["prompt"]
    assert visual["prompt"] == visual_changed["prompt"]
    assert visual["image_jpeg"] == visual_changed["image_jpeg"]
    assert multimodal["prompt"] == multimodal_changed["prompt"]
    for prompt in (numerical["prompt"], visual["prompt"], multimodal["prompt"]):
        assert "9:40-1st" not in prompt
        assert "5 - 4" not in prompt
        assert "critical_moment" not in prompt


def test_visual_prompt_does_not_include_probability_table() -> None:
    record = _record()
    visual = prepare_visual_input(record, "abductive_reasoning", generate_chart=True)
    assert "Time | Team A Win Prob | Team B Win Prob" not in visual["prompt"]
    assert AFTER_CRITICAL_EVENT_LABEL not in visual["prompt"]


def test_corrected_prompts_change_fingerprints_and_cache_version() -> None:
    record = _record()
    numerical = prepare_numerical_input(record, "abductive_reasoning")
    visual = prepare_visual_input(record, "abductive_reasoning", generate_chart=True)
    multimodal = prepare_multimodal_input(record, "abductive_reasoning")
    old_prompt = numerical["prompt"].replace(
        "After critical event | 0.620 | 0.380\n9:27-1st | 0.610 | 0.390\n9:11-1st | 0.580 | 0.420",
        "9:27-1st | 0.620 | 0.380\n9:11-1st | 0.610 | 0.390",
    )
    new_fingerprint = input_fingerprint(
        model="gpt-6-luna",
        configuration="numerical",
        task="abductive_reasoning",
        observation_index=0,
        prompt=numerical["prompt"],
        image_jpeg=None,
    )
    old_fingerprint = input_fingerprint(
        model="gpt-6-luna",
        configuration="numerical",
        task="abductive_reasoning",
        observation_index=0,
        prompt=old_prompt,
        image_jpeg=None,
    )
    visual_fingerprint = input_fingerprint(
        model="gpt-6-luna",
        configuration="visual",
        task="abductive_reasoning",
        observation_index=0,
        prompt=visual["prompt"],
        image_jpeg=visual["image_jpeg"],
    )
    assert new_fingerprint != old_fingerprint
    assert visual_fingerprint
    assert multimodal["prompt"]
    assert INPUT_PREPARATION_VERSION == "numerical-visual-multimodal-v2"
    assert token_cache_key()["input_preparation_version"] == INPUT_PREPARATION_VERSION


def test_all_real_abductive_observations_preserve_alignment() -> None:
    dataset_path = DATASET_ROOT / "reasoning" / "abductive_reasoning.jsonl"
    if not dataset_path.exists():
        pytest.skip("TSRBench abductive dataset is not available")

    records = load_task("abductive_reasoning")
    assert len(records) == 150
    chart_hashes = []
    for index, record in enumerate(records):
        history_times = record["context"]["history_times"]
        future_times = record["context"]["future_times"]
        team_a_history = record["numerical_time_series"]["wp_Team A"]["history"]
        team_a_future = record["numerical_time_series"]["wp_Team A"]["future"]
        team_b_history = record["numerical_time_series"]["wp_Team B"]["history"]
        team_b_future = record["numerical_time_series"]["wp_Team B"]["future"]
        numerical = prepare_numerical_input(record, "abductive_reasoning")
        multimodal = prepare_multimodal_input(record, "abductive_reasoning", generate_chart=False)
        visual = prepare_visual_input(
            record, "abductive_reasoning", image_jpeg=None, generate_chart=False
        )
        numerical_rows = _table_rows(numerical["prompt"])
        multimodal_rows = _table_rows(multimodal["prompt"])
        assert numerical_rows == multimodal_rows
        expected_rows = len(history_times) + 1 + len(future_times)
        assert len(numerical_rows) == expected_rows
        parsed = []
        for row in numerical_rows:
            label, team_a, team_b = [part.strip() for part in row.split("|")]
            parsed.append((label, team_a, team_b))
        for offset, time in enumerate(history_times):
            assert parsed[offset] == (
                time,
                f"{team_a_history[offset]:.3f}",
                f"{team_b_history[offset]:.3f}",
            )
        boundary = parsed[len(history_times)]
        assert boundary == (
            AFTER_CRITICAL_EVENT_LABEL,
            f"{team_a_future[0]:.3f}",
            f"{team_b_future[0]:.3f}",
        )
        assert sum(1 for label, _, _ in parsed if label == AFTER_CRITICAL_EVENT_LABEL) == 1
        for offset, time in enumerate(future_times):
            assert parsed[len(history_times) + 1 + offset] == (
                time,
                f"{team_a_future[offset + 1]:.3f}",
                f"{team_b_future[offset + 1]:.3f}",
            )
        represented = [(team_a, team_b) for _, team_a, team_b in parsed]
        original = [
            (f"{team_a:.3f}", f"{team_b:.3f}")
            for team_a, team_b in zip(
                team_a_history + team_a_future,
                team_b_history + team_b_future,
                strict=True,
            )
        ]
        assert represented == original
        assert AFTER_CRITICAL_EVENT_LABEL not in visual["prompt"]
        chart_path = chart_path_for_task("abductive_reasoning", index, CHARTS_ROOT)
        jpeg = load_chart_jpeg(chart_path)
        assert jpeg is not None
        chart_hashes.append(sha256(jpeg).hexdigest())
        visual_prepared = prepare_visual_input(
            record,
            "abductive_reasoning",
            image_jpeg=jpeg,
            generate_chart=False,
        )
        assert visual_prepared["image_jpeg"] == jpeg
        assert visual_prepared["prompt"] == visual["prompt"]

    assert len(chart_hashes) == 150
    empty_future = [
        index for index, record in enumerate(records) if not record["context"]["future_times"]
    ]
    assert empty_future == [9]
