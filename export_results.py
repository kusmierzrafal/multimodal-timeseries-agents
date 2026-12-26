"""Export compact thesis research data from explicitly selected experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from experiments import git_state
from inference import (
    MODEL_PRICING,
    PRICING_SOURCE,
    PRICING_VERIFIED_ON,
    estimated_cost_for_record,
    normalize_answer_letter,
)
from results import (
    CATEGORY_TASKS,
    EXPERIMENTS_ROOT,
    PUBLISHED_RESULTS_PATH,
    TASK_COLUMNS,
    _collect_configuration_predictions,
    _observation_in_task,
    _paired_observations,
    _settings_signature,
    common_observation_ids,
    dataset_revision_compatible,
    evaluation_rules_compatible,
    filter_records_for_comparison,
    load_experiment,
    load_published_results,
    summarize_records,
    unique_prediction_records,
)
from tsrbench import CATEGORIES

EXPORT_SCHEMA_VERSION = "baseline-export-v1"
CONFIGURATION_ORDER = ("numerical", "visual", "multimodal")
PAIRWISE_COMPARISONS = (
    ("numerical", "visual"),
    ("numerical", "multimodal"),
    ("visual", "multimodal"),
)
CORRECTNESS_COMBINATIONS = (
    (1, 1, 1),
    (1, 1, 0),
    (1, 0, 1),
    (1, 0, 0),
    (0, 1, 1),
    (0, 1, 0),
    (0, 0, 1),
    (0, 0, 0),
)
EXPORT_FILES = (
    "metadata.json",
    "performance.csv",
    "complementarity.csv",
    "correctness_patterns.csv",
    "statistical_tests.csv",
    "efficiency.csv",
    "published_reference.csv",
)
PERFORMANCE_FIELDS = (
    "scope",
    "experiment_id",
    "configuration",
    "level",
    "name",
    "selected",
    "scored",
    "correct",
    "incorrect",
    "invalid",
    "technical_failures",
    "coverage",
    "benchmark_accuracy",
    "strict_accuracy",
)
COMPLEMENTARITY_FIELDS = (
    "scope",
    "task",
    "common_observations",
    "numerical_correct",
    "visual_correct",
    "multimodal_correct",
    "both_numerical_visual_correct",
    "numerical_only_correct",
    "visual_only_correct",
    "neither_numerical_visual_correct",
    "numerical_visual_oracle_correct",
    "three_way_oracle_correct",
    "numerical_visual_agreement",
    "numerical_visual_disagreement",
    "excluded_observations",
    "numerical_accuracy",
    "visual_accuracy",
    "multimodal_accuracy",
    "both_numerical_visual_correct_rate",
    "numerical_only_correct_rate",
    "visual_only_correct_rate",
    "neither_numerical_visual_correct_rate",
    "numerical_visual_oracle_accuracy",
    "three_way_oracle_accuracy",
    "numerical_visual_oracle_gap_vs_multimodal_pp",
    "numerical_visual_agreement_rate",
)
PATTERN_FIELDS = (
    "scope",
    "task",
    "numerical_correct",
    "visual_correct",
    "multimodal_correct",
    "count",
)
STATISTICAL_FIELDS = (
    "comparison",
    "configuration_a",
    "configuration_b",
    "common_observations",
    "a_correct_b_incorrect",
    "a_incorrect_b_correct",
    "discordant_pairs",
    "accuracy_difference_pp",
    "exact_two_sided_p_value",
    "holm_adjusted_p_value",
    "assumption",
)
EFFICIENCY_FIELDS = (
    "experiment_id",
    "configuration",
    "selected",
    "scored",
    "actual_model_calls",
    "reused_predictions",
    "underlying_input_tokens",
    "underlying_cached_input_tokens",
    "underlying_cache_write_tokens",
    "underlying_output_tokens",
    "underlying_reasoning_tokens",
    "incremental_input_tokens",
    "incremental_cached_input_tokens",
    "incremental_cache_write_tokens",
    "incremental_output_tokens",
    "incremental_reasoning_tokens",
    "mean_fresh_call_latency_seconds",
    "median_fresh_call_latency_seconds",
    "p95_fresh_call_latency_seconds",
    "recorded_concurrency",
    "underlying_estimated_cost_usd",
    "incremental_estimated_cost_usd",
    "incremental_estimated_cost_per_scored_observation_usd",
    "incremental_estimated_cost_per_1000_scored_observations_usd",
)
PUBLISHED_FIELDS = (
    "source",
    "label",
    "model",
    "configuration",
    "modality",
    "publication",
    "table",
    "verified_on",
    "PR",
    "NU",
    "AD",
    "SA",
    "ER",
    "CD",
    "AR",
    "TR",
    "NR",
    "DR",
    "IR",
    "TSF",
    "EP",
    "QualDM",
    "QuantDM",
    "Overall",
)


class ExportError(ValueError):
    """Raised when selected experiments cannot be exported."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export compact thesis research data from selected experiments."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        required=True,
        help="Explicit experiment IDs to export. Modification time is not used.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory for CSV and JSON research files.",
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=EXPERIMENTS_ROOT,
        help="Directory containing experiment subdirectories.",
    )
    parser.add_argument(
        "--published-results",
        type=Path,
        default=PUBLISHED_RESULTS_PATH,
        help="Published TSRBench reference scores.",
    )
    return parser.parse_args(argv)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def fraction(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def percentage_points(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return (left - right) * 100


def nearest_rank_percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100 * len(ordered)))
    return ordered[rank - 1]


def exact_mcnemar_p_value(a_only: int, b_only: int) -> float:
    """Return the exact two-sided McNemar p-value from discordant pair counts."""
    if a_only < 0 or b_only < 0:
        raise ValueError("Discordant pair counts must be non-negative.")
    n_discordant = a_only + b_only
    if n_discordant == 0:
        return 1.0
    tail = min(a_only, b_only)
    cumulative = sum(math.comb(n_discordant, k) for k in range(tail + 1))
    p_value = (2 * cumulative) / (2**n_discordant)
    return min(1.0, p_value)


def holm_adjusted_p_values(p_values: list[float]) -> list[float]:
    """Apply Holm correction and return adjusted values in the original order."""
    count = len(p_values)
    if count == 0:
        return []
    ordered = sorted(enumerate(p_values), key=lambda item: (item[1], item[0]))
    adjusted = [0.0] * count
    running = 0.0
    for rank, (index, p_value) in enumerate(ordered):
        candidate = min(1.0, (count - rank) * p_value)
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def agreement_label(record: dict) -> str | None:
    predicted = record.get("predicted_answer")
    if not isinstance(predicted, str):
        return None
    normalized = normalize_answer_letter(predicted)
    if not normalized:
        return None
    return normalized[0].lower()


def load_selected_experiments(
    experiment_ids: list[str],
    experiments_root: Path,
) -> list[dict]:
    if not experiment_ids:
        raise ExportError("At least one experiment ID is required.")
    if len(experiment_ids) != len(set(experiment_ids)):
        raise ExportError("Duplicate experiment IDs are not allowed.")

    experiments = []
    missing = []
    for experiment_id in experiment_ids:
        loaded = load_experiment(Path(experiments_root) / experiment_id)
        if loaded is None:
            missing.append(experiment_id)
            continue
        experiments.append(loaded)
    if missing:
        raise ExportError("Missing experiments: " + ", ".join(missing))
    return experiments


def require_compatible_baselines(experiments: list[dict]) -> dict[str, dict]:
    if not dataset_revision_compatible(experiments):
        raise ExportError("Selected experiments use incompatible dataset fingerprints.")
    if not evaluation_rules_compatible(experiments):
        raise ExportError("Selected experiments use incompatible evaluation versions.")

    signatures = {_settings_signature(item["config"]) for item in experiments}
    if len(signatures) > 1:
        raise ExportError(
            "Selected experiments use incompatible dataset revisions, evaluation "
            "rules, or inference settings."
        )

    models = {item["config"].get("model") for item in experiments}
    if len(models) != 1:
        raise ExportError("Selected experiments must use the same model.")

    by_configuration: dict[str, dict] = {}
    for experiment in experiments:
        configuration = experiment["config"].get("configuration")
        if configuration not in CONFIGURATION_ORDER:
            raise ExportError(f"Unsupported configuration: {configuration}")
        if configuration in by_configuration:
            raise ExportError(
                f"Select one experiment per configuration. Duplicate {configuration}."
            )
        by_configuration[configuration] = experiment

    missing = [name for name in CONFIGURATION_ORDER if name not in by_configuration]
    if missing:
        raise ExportError(
            "Paired export requires Numerical, Visual, and Multimodal experiments. "
            "Missing: " + ", ".join(missing)
        )
    return by_configuration


def selected_ids(experiment: dict) -> list[str]:
    return list(experiment["config"].get("selected_observation_ids") or [])


def completed_records(experiment: dict) -> list[dict]:
    return unique_prediction_records(experiment["records"])


def records_for_scope(
    experiment: dict,
    observation_ids: set[str] | None,
) -> list[dict]:
    return filter_records_for_comparison(experiment["records"], observation_ids)


def level_records(records: list[dict], level: str, name: str) -> list[dict]:
    if level == "overall":
        return records
    if level == "category":
        tasks = CATEGORY_TASKS[name]
        return [record for record in records if record.get("task") in tasks]
    column = next(column for column, _ in TASK_COLUMNS if column == name)
    key = next(key for item_column, key in TASK_COLUMNS if item_column == column)
    return [record for record in records if _observation_in_task(record, column, key)]


def selected_count_for_level(
    experiment: dict,
    records: list[dict],
    level: str,
    name: str,
) -> int:
    selected = set(selected_ids(experiment))
    scoped = [record for record in records if record.get("observation_id") in selected]
    if level == "overall":
        return len(selected)
    return len(level_records(scoped, level, name))


def performance_row(
    experiment: dict,
    *,
    scope: str,
    level: str,
    name: str,
    observation_ids: set[str] | None,
) -> dict:
    all_records = completed_records(experiment)
    scoped_records = records_for_scope(experiment, observation_ids)
    selected = selected_count_for_level(experiment, all_records, level, name)
    original = summarize_records(level_records(all_records, level, name), selected)
    summary = summarize_records(level_records(scoped_records, level, name), selected)
    return {
        "scope": scope,
        "experiment_id": experiment["experiment_id"],
        "configuration": experiment["config"].get("configuration"),
        "level": level,
        "name": name,
        "selected": selected,
        "scored": summary["scored"],
        "correct": summary["correct"],
        "incorrect": summary["incorrect"],
        "invalid": summary["invalid"],
        "technical_failures": summary["api_failure"],
        "coverage": original["coverage"],
        "benchmark_accuracy": summary["benchmark_accuracy"],
        "strict_accuracy": summary["strict_accuracy"],
    }


def performance_rows(
    by_configuration: dict[str, dict],
    common_ids: set[str],
) -> list[dict]:
    rows = []
    levels = (
        [("overall", "Overall")]
        + [("category", category) for category in CATEGORIES]
        + [("task", column) for column, _ in TASK_COLUMNS]
    )
    for scope, observation_ids in (
        ("configuration", None),
        ("common", common_ids),
    ):
        for configuration in CONFIGURATION_ORDER:
            experiment = by_configuration[configuration]
            for level, name in levels:
                rows.append(
                    performance_row(
                        experiment,
                        scope=scope,
                        level=level,
                        name=name,
                        observation_ids=observation_ids,
                    )
                )
    return rows


def paired_records(by_configuration: dict[str, dict]) -> tuple[list[tuple], int, set[str]]:
    numerical, numerical_conflicts = _collect_configuration_predictions(
        list(by_configuration.values()), "numerical", None
    )
    visual, visual_conflicts = _collect_configuration_predictions(
        list(by_configuration.values()), "visual", None
    )
    multimodal, multimodal_conflicts = _collect_configuration_predictions(
        list(by_configuration.values()), "multimodal", None
    )
    conflicts = numerical_conflicts + visual_conflicts + multimodal_conflicts
    if conflicts:
        raise ExportError("; ".join(conflicts))
    paired, excluded = _paired_observations(numerical, visual, multimodal)
    common_ids = {item[0] for item in paired}
    return paired, excluded, common_ids


def complementarity_counts(paired: list[tuple], task: str | None = None) -> dict:
    rows = paired
    if task is not None:
        key = next(item_key for item_column, item_key in TASK_COLUMNS if item_column == task)
        rows = [item for item in paired if _observation_in_task(item[1], task, key)]

    return {
        "common_observations": len(rows),
        "numerical_correct": sum(1 for item in rows if item[2]),
        "visual_correct": sum(1 for item in rows if item[3]),
        "multimodal_correct": sum(1 for item in rows if item[4]),
        "both_numerical_visual_correct": sum(1 for item in rows if item[2] and item[3]),
        "numerical_only_correct": sum(1 for item in rows if item[2] and not item[3]),
        "visual_only_correct": sum(1 for item in rows if (not item[2]) and item[3]),
        "neither_numerical_visual_correct": sum(
            1 for item in rows if (not item[2]) and (not item[3])
        ),
        "numerical_visual_oracle_correct": sum(1 for item in rows if item[2] or item[3]),
        "three_way_oracle_correct": sum(1 for item in rows if item[2] or item[3] or item[4]),
        "rows": rows,
    }


def excluded_observation_ids(
    by_configuration: dict[str, dict],
    common_ids: set[str],
) -> set[str]:
    selected = set()
    for experiment in by_configuration.values():
        selected.update(selected_ids(experiment))
    return selected - common_ids


def records_by_observation_id(by_configuration: dict[str, dict]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for configuration in CONFIGURATION_ORDER:
        for record in completed_records(by_configuration[configuration]):
            observation_id = record.get("observation_id")
            if observation_id and observation_id not in records:
                records[str(observation_id)] = record
    return records


def excluded_count_for_task(
    excluded_ids: set[str],
    records: dict[str, dict],
    task: str | None,
) -> int:
    if task is None:
        return len(excluded_ids)
    key = next(item_key for item_column, item_key in TASK_COLUMNS if item_column == task)
    return sum(
        1
        for observation_id in excluded_ids
        if (record := records.get(observation_id)) is not None
        and _observation_in_task(record, task, key)
    )


def complementarity_row(
    *,
    scope: str,
    task: str,
    paired: list[tuple],
    visual_by_id: dict[str, dict],
    excluded_observations: int,
) -> dict:
    counts = complementarity_counts(paired, None if scope == "overall" else task)
    rows = counts.pop("rows")
    agreement = 0
    disagreement = 0
    for observation, numerical_record, *_ in rows:
        numerical_label = agreement_label(numerical_record)
        visual_label = agreement_label(visual_by_id[observation])
        if numerical_label is not None and numerical_label == visual_label:
            agreement += 1
        else:
            disagreement += 1
    common = counts["common_observations"]
    numerical_accuracy = fraction(counts["numerical_correct"], common)
    visual_accuracy = fraction(counts["visual_correct"], common)
    multimodal_accuracy = fraction(counts["multimodal_correct"], common)
    nv_oracle_accuracy = fraction(counts["numerical_visual_oracle_correct"], common)
    return {
        "scope": scope,
        "task": task,
        **counts,
        "numerical_visual_agreement": agreement,
        "numerical_visual_disagreement": disagreement,
        "excluded_observations": excluded_observations,
        "numerical_accuracy": numerical_accuracy,
        "visual_accuracy": visual_accuracy,
        "multimodal_accuracy": multimodal_accuracy,
        "both_numerical_visual_correct_rate": fraction(
            counts["both_numerical_visual_correct"], common
        ),
        "numerical_only_correct_rate": fraction(counts["numerical_only_correct"], common),
        "visual_only_correct_rate": fraction(counts["visual_only_correct"], common),
        "neither_numerical_visual_correct_rate": fraction(
            counts["neither_numerical_visual_correct"], common
        ),
        "numerical_visual_oracle_accuracy": nv_oracle_accuracy,
        "three_way_oracle_accuracy": fraction(counts["three_way_oracle_correct"], common),
        "numerical_visual_oracle_gap_vs_multimodal_pp": percentage_points(
            nv_oracle_accuracy, multimodal_accuracy
        ),
        "numerical_visual_agreement_rate": fraction(agreement, common),
    }


def complementarity_rows(
    paired: list[tuple],
    visual_by_id: dict[str, dict],
    excluded_ids: set[str],
    records: dict[str, dict],
) -> list[dict]:
    rows = [
        complementarity_row(
            scope="overall",
            task="Overall",
            paired=paired,
            visual_by_id=visual_by_id,
            excluded_observations=excluded_count_for_task(excluded_ids, records, None),
        )
    ]
    for column, _ in TASK_COLUMNS:
        rows.append(
            complementarity_row(
                scope="task",
                task=column,
                paired=paired,
                visual_by_id=visual_by_id,
                excluded_observations=excluded_count_for_task(excluded_ids, records, column),
            )
        )
    return rows


def pattern_rows(paired: list[tuple]) -> list[dict]:
    rows = []
    scopes = [("overall", "Overall", paired)]
    for column, key in TASK_COLUMNS:
        scopes.append(
            (
                "task",
                column,
                [item for item in paired if _observation_in_task(item[1], column, key)],
            )
        )
    for scope, task, items in scopes:
        counts = Counter((int(item[2]), int(item[3]), int(bool(item[4]))) for item in items)
        for numerical_correct, visual_correct, multimodal_correct in CORRECTNESS_COMBINATIONS:
            rows.append(
                {
                    "scope": scope,
                    "task": task,
                    "numerical_correct": numerical_correct,
                    "visual_correct": visual_correct,
                    "multimodal_correct": multimodal_correct,
                    "count": counts[(numerical_correct, visual_correct, multimodal_correct)],
                }
            )
    return rows


def statistical_rows(paired: list[tuple]) -> list[dict]:
    flags = {
        "numerical": [item[2] for item in paired],
        "visual": [item[3] for item in paired],
        "multimodal": [bool(item[4]) for item in paired],
    }
    raw_rows = []
    p_values = []
    for configuration_a, configuration_b in PAIRWISE_COMPARISONS:
        a_only = 0
        b_only = 0
        a_correct = 0
        b_correct = 0
        for left, right in zip(flags[configuration_a], flags[configuration_b], strict=True):
            a_correct += int(left)
            b_correct += int(right)
            if left and not right:
                a_only += 1
            elif (not left) and right:
                b_only += 1
        common = len(paired)
        p_value = exact_mcnemar_p_value(a_only, b_only)
        p_values.append(p_value)
        raw_rows.append(
            {
                "comparison": f"{configuration_a}_vs_{configuration_b}",
                "configuration_a": configuration_a,
                "configuration_b": configuration_b,
                "common_observations": common,
                "a_correct_b_incorrect": a_only,
                "a_incorrect_b_correct": b_only,
                "discordant_pairs": a_only + b_only,
                "accuracy_difference_pp": percentage_points(
                    fraction(a_correct, common), fraction(b_correct, common)
                ),
                "exact_two_sided_p_value": p_value,
                "assumption": (
                    "Exploratory exact two-sided McNemar test. The calculation "
                    "treats paired observations as independent."
                ),
            }
        )
    adjusted = holm_adjusted_p_values(p_values)
    for row, holm_p in zip(raw_rows, adjusted, strict=True):
        row["holm_adjusted_p_value"] = holm_p
    return raw_rows


def token_sum(records: list[dict], field: str) -> int:
    return sum(record.get(field) or 0 for record in records)


def efficiency_row_for_experiment(experiment: dict) -> dict:
    records = completed_records(experiment)
    selected = len(selected_ids(experiment))
    summary = summarize_records(records, selected)
    fresh = [
        record
        for record in records
        if not record.get("reused")
        and record.get("response_status") not in {"missing_input", "ambiguous", "in_flight"}
    ]
    reused = [record for record in records if record.get("reused")]
    latencies = [
        record["latency_seconds"] for record in fresh if record.get("latency_seconds") is not None
    ]
    underlying_costs = [
        cost for record in records if (cost := estimated_cost_for_record(record)) is not None
    ]
    incremental_costs = [
        cost for record in fresh if (cost := estimated_cost_for_record(record)) is not None
    ]
    scored = summary["scored"]
    incremental_cost = sum(incremental_costs) if incremental_costs else 0.0
    return {
        "experiment_id": experiment["experiment_id"],
        "configuration": experiment["config"].get("configuration"),
        "selected": selected,
        "scored": scored,
        "actual_model_calls": len(fresh),
        "reused_predictions": len(reused),
        "underlying_input_tokens": token_sum(records, "input_tokens"),
        "underlying_cached_input_tokens": token_sum(records, "cached_input_tokens"),
        "underlying_cache_write_tokens": token_sum(records, "cache_write_tokens"),
        "underlying_output_tokens": token_sum(records, "output_tokens"),
        "underlying_reasoning_tokens": token_sum(records, "reasoning_tokens"),
        "incremental_input_tokens": token_sum(fresh, "input_tokens"),
        "incremental_cached_input_tokens": token_sum(fresh, "cached_input_tokens"),
        "incremental_cache_write_tokens": token_sum(fresh, "cache_write_tokens"),
        "incremental_output_tokens": token_sum(fresh, "output_tokens"),
        "incremental_reasoning_tokens": token_sum(fresh, "reasoning_tokens"),
        "mean_fresh_call_latency_seconds": (
            (sum(latencies) / len(latencies)) if latencies else None
        ),
        "median_fresh_call_latency_seconds": (statistics.median(latencies) if latencies else None),
        "p95_fresh_call_latency_seconds": nearest_rank_percentile(latencies, 95),
        "recorded_concurrency": experiment["config"].get("max_workers"),
        "underlying_estimated_cost_usd": sum(underlying_costs) if underlying_costs else None,
        "incremental_estimated_cost_usd": incremental_cost,
        "incremental_estimated_cost_per_scored_observation_usd": (
            (incremental_cost / scored) if scored else None
        ),
        "incremental_estimated_cost_per_1000_scored_observations_usd": (
            (incremental_cost / scored) * 1000 if scored else None
        ),
    }


def published_rows(path: Path) -> list[dict]:
    payload = load_published_results(path)
    source = payload["source"]
    rows = []
    for item in payload["results"]:
        row = {
            "source": "published_reference",
            "label": item["label"],
            "model": item["model"],
            "configuration": item["configuration"],
            "modality": item["modality"],
            "publication": source.get("publication"),
            "table": source.get("table"),
            "verified_on": source.get("verified_on"),
        }
        for column, _ in TASK_COLUMNS:
            row[column] = float(Decimal(str(item["scores"][column])) / Decimal(100))
        row["Overall"] = float(Decimal(str(item["scores"]["Overall"])) / Decimal(100))
        rows.append(row)
    return rows


def excluded_observation_notes(
    by_configuration: dict[str, dict],
    common_ids: set[str],
) -> list[dict]:
    selected = set()
    statuses: dict[str, dict[str, str | None]] = {}
    for configuration, experiment in by_configuration.items():
        records = {
            record["observation_id"]: record.get("response_status")
            for record in completed_records(experiment)
            if record.get("observation_id")
        }
        for observation_id in selected_ids(experiment):
            selected.add(observation_id)
            statuses.setdefault(observation_id, {})[configuration] = records.get(observation_id)
    notes = []
    for observation_id in sorted(selected - common_ids):
        observation_statuses = statuses.get(observation_id, {})
        parts = [
            f"{configuration}={observation_statuses.get(configuration) or 'missing'}"
            for configuration in CONFIGURATION_ORDER
        ]
        notes.append(
            {
                "observation_id": observation_id,
                "reason": (
                    "Excluded from paired analysis because the observation was not "
                    "successfully scored in every selected configuration: " + ", ".join(parts) + "."
                ),
            }
        )
    return notes


def reuse_provenance(by_configuration: dict[str, dict]) -> list[dict]:
    rows = []
    for configuration in CONFIGURATION_ORDER:
        experiment = by_configuration[configuration]
        reused = [record for record in completed_records(experiment) if record.get("reused")]
        origins = Counter(record.get("originating_experiment_id") or "unknown" for record in reused)
        rows.append(
            {
                "configuration": configuration,
                "experiment_id": experiment["experiment_id"],
                "reused_predictions": len(reused),
                "originating_experiment_ids": dict(sorted(origins.items())),
                "note": (
                    "Reused predictions are compatible historical results. They are "
                    "not additional independent samples."
                ),
            }
        )
    return rows


def experiment_metadata(experiment: dict) -> dict:
    records = completed_records(experiment)
    selected = selected_ids(experiment)
    summary = summarize_records(records, len(selected))
    timestamps = [record.get("timestamp") for record in records if record.get("timestamp")]
    returned_models = sorted(
        {record.get("model_returned") for record in records if record.get("model_returned")}
    )
    return {
        "experiment_id": experiment["experiment_id"],
        "configuration": experiment["config"].get("configuration"),
        "model_requested": experiment["config"].get("model"),
        "model_returned": returned_models,
        "inference_parameters": experiment["config"].get("inference_parameters"),
        "experiment_git_commit": experiment["config"].get("git_commit"),
        "experiment_working_tree_dirty": experiment["config"].get("working_tree_dirty"),
        "dataset_fingerprint": experiment["config"].get("dataset_fingerprint"),
        "input_preparation_version": experiment["config"].get("input_preparation_version"),
        "evaluation_version": experiment["config"].get("evaluation_version"),
        "created_at": experiment["config"].get("created_at"),
        "first_result_at": min(timestamps) if timestamps else None,
        "last_result_at": max(timestamps) if timestamps else None,
        "status": experiment["config"].get("status"),
        "max_workers": experiment["config"].get("max_workers"),
        "selected": summary["selected"],
        "scored": summary["scored"],
        "correct": summary["correct"],
        "incorrect": summary["incorrect"],
        "invalid": summary["invalid"],
        "technical_failures": summary["api_failure"],
        "reused_predictions": sum(1 for record in records if record.get("reused")),
        "coverage": summary["coverage"],
        "benchmark_accuracy": summary["benchmark_accuracy"],
        "strict_accuracy": summary["strict_accuracy"],
    }


def build_metadata(
    by_configuration: dict[str, dict],
    common_ids: set[str],
    published_path: Path,
) -> dict:
    export_git = git_state()
    published = load_published_results(published_path)
    model = next(iter(by_configuration.values()))["config"].get("model")
    return {
        "export_schema_version": EXPORT_SCHEMA_VERSION,
        "exported_at": utc_now(),
        "export_git_commit": export_git.get("git_commit"),
        "export_working_tree_dirty": export_git.get("working_tree_dirty"),
        "units": {
            "accuracy": "fraction between 0 and 1",
            "coverage": "fraction between 0 and 1",
            "percentage_point_fields": "percentage points",
            "cost": "USD, locally estimated from provider-reported usage",
            "latency": "seconds",
            "tokens": "provider-reported token counts",
        },
        "evaluation_scopes": {
            "configuration": (
                "Each configuration is scored on its own successfully parsed answers. "
                "Coverage uses the original selected-observation count."
            ),
            "common": (
                "Paired analyses use observations successfully scored in every "
                "selected baseline configuration."
            ),
        },
        "oracle_definition": (
            "Oracle values are theoretical upper bounds for a selector restricted "
            "to the available configuration predictions. They are not the accuracy "
            "of an executable decision system."
        ),
        "agreement_definition": (
            "Numerical-Visual agreement uses the first character of the TSRBench-"
            "normalized predicted answer, matching the scoring rule. Answers outside "
            "the available choice labels remain in the paired set when the response "
            "was successfully parsed, and they are scored by the same first-character "
            "rule."
        ),
        "statistical_tests": (
            "Exact two-sided McNemar tests with Holm correction across the three "
            "overall pairwise comparisons. These tests are exploratory and assume "
            "independent paired observations."
        ),
        "pricing": {
            "source": PRICING_SOURCE,
            "verified_on": PRICING_VERIFIED_ON,
            "model": model,
            "rates_usd_per_token": MODEL_PRICING.get(model),
            "note": (
                "Estimated costs are recomputed from stored usage with the existing "
                "cost accounting. They are not invoices."
            ),
        },
        "published_reference": {
            "source": published["source"],
            "perception_label_mapping": {
                "PR": "Pattern Recognition",
                "NU": "Noise Understanding",
                "AD": "Anolmaly Detection",
                "SA": "Similarity Analysis",
                "table_2_fourth_perception_header": "CA",
            },
            "units": "fraction between 0 and 1",
            "note": (
                "Published scores are historical aggregate references, not matched "
                "individual predictions from this project."
            ),
        },
        "common_scored_observations": len(common_ids),
        "excluded_observations": excluded_observation_notes(by_configuration, common_ids),
        "reused_prediction_provenance": reuse_provenance(by_configuration),
        "experiments": [
            experiment_metadata(by_configuration[configuration])
            for configuration in CONFIGURATION_ORDER
        ],
        "files": list(EXPORT_FILES),
    }


def csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return value


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in fieldnames})


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def export_results(
    experiment_ids: list[str],
    output_dir: Path,
    *,
    experiments_root: Path | None = None,
    published_results: Path | None = None,
) -> dict[str, Path]:
    root = Path(experiments_root) if experiments_root is not None else EXPERIMENTS_ROOT
    published_path = (
        Path(published_results) if published_results is not None else PUBLISHED_RESULTS_PATH
    )
    experiments = load_selected_experiments(experiment_ids, root)
    by_configuration = require_compatible_baselines(experiments)
    paired, _excluded, common_ids = paired_records(by_configuration)
    expected_common = common_observation_ids(list(by_configuration.values()))
    if common_ids != expected_common:
        raise ExportError("Paired observation identity does not match scored intersection.")

    visual_by_id, visual_conflicts = _collect_configuration_predictions(
        list(by_configuration.values()), "visual", None
    )
    if visual_conflicts:
        raise ExportError("; ".join(visual_conflicts))

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written = {
        "metadata.json": output / "metadata.json",
        "performance.csv": output / "performance.csv",
        "complementarity.csv": output / "complementarity.csv",
        "correctness_patterns.csv": output / "correctness_patterns.csv",
        "statistical_tests.csv": output / "statistical_tests.csv",
        "efficiency.csv": output / "efficiency.csv",
        "published_reference.csv": output / "published_reference.csv",
    }
    write_json(
        written["metadata.json"], build_metadata(by_configuration, common_ids, published_path)
    )
    write_csv(
        written["performance.csv"],
        PERFORMANCE_FIELDS,
        performance_rows(by_configuration, common_ids),
    )
    write_csv(
        written["complementarity.csv"],
        COMPLEMENTARITY_FIELDS,
        complementarity_rows(
            paired,
            visual_by_id,
            excluded_observation_ids(by_configuration, common_ids),
            records_by_observation_id(by_configuration),
        ),
    )
    write_csv(written["correctness_patterns.csv"], PATTERN_FIELDS, pattern_rows(paired))
    write_csv(written["statistical_tests.csv"], STATISTICAL_FIELDS, statistical_rows(paired))
    write_csv(
        written["efficiency.csv"],
        EFFICIENCY_FIELDS,
        [efficiency_row_for_experiment(by_configuration[name]) for name in CONFIGURATION_ORDER],
    )
    write_csv(written["published_reference.csv"], PUBLISHED_FIELDS, published_rows(published_path))
    return written


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        written = export_results(
            args.experiments,
            args.output,
            experiments_root=args.experiments_root,
            published_results=args.published_results,
        )
    except ExportError as exc:
        print(exc, file=sys.stderr)
        return 1
    for name in EXPORT_FILES:
        print(written[name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
