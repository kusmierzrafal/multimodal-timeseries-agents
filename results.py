"""Load persisted results, score predictions, and build comparative tables."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from inference import (
    MODELS,
    estimated_cost_for_record,
    normalize_answer_letter,
    parse_model_response,
)
from tsrbench import PROJECT_ROOT, ground_truth_payload

EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"
PUBLISHED_RESULTS_PATH = PROJECT_ROOT / "published_tsrbench_results.json"
SCORED_STATUSES = {"correct", "incorrect"}
TASK_COLUMNS = (
    ("PR", "Pattern Recognition"),
    ("NU", "Noise Understanding"),
    ("AD", "Anolmaly Detection"),
    ("SA", "Similarity Analysis"),
    ("ER", "etiological_reasoning"),
    ("CD", "causal_reasoning"),
    ("AR", "abductive_reasoning"),
    ("TR", "temporal_relation_reasoning"),
    ("NR", "numerical_reasoning"),
    ("DR", "deductive_reasoning"),
    ("IR", "inductive_reasoning"),
    ("TSF", "time_series_forecasting"),
    ("EP", "event_prediction"),
    ("QualDM", "qualitative_decision"),
    ("QuantDM", "quantitative_decision"),
)
CATEGORY_TASKS = {
    "Perception": ("perception",),
    "Reasoning": (
        "etiological_reasoning",
        "causal_reasoning",
        "abductive_reasoning",
        "temporal_relation_reasoning",
        "numerical_reasoning",
        "deductive_reasoning",
        "inductive_reasoning",
    ),
    "Prediction": ("time_series_forecasting", "event_prediction"),
    "Decision": ("qualitative_decision", "quantitative_decision"),
}
PERCEPTION_COUNTS = {
    "PR": 371,
    "NU": 87,
    "AD": 129,
    "SA": 113,
}
TASK_DISPLAY_NAMES = {
    column: (key if column in PERCEPTION_COUNTS else key.replace("_", " ").capitalize())
    for column, key in TASK_COLUMNS
}
COMPLEMENTARITY_PERCENT_KEYS = (
    "Numerical (%)",
    "Visual (%)",
    "Both correct (%)",
    "Numerical only (%)",
    "Visual only (%)",
    "Neither correct (%)",
    "Oracle (%)",
    "Multimodal (%)",
)


def observation_id(task: str, index: int) -> str:
    return f"{task}:{index:04d}"


def ground_truth_answer(record: dict, task: str) -> str:
    return str(ground_truth_payload(record, task)["answer"])


def evaluate_prediction(raw_response: str | None, ground_truth: str) -> dict:
    """Score one response using original TSRBench comparison after safe parsing.

    Original evaluate.py skips unparseable responses. Benchmark-compatible
    accuracy therefore uses successfully scored observations only. Strict
    accuracy counts invalid responses as incorrect.
    """
    parsed = parse_model_response(raw_response)
    if parsed["status"] != "parsed":
        return {
            "response_status": "invalid",
            "predicted_answer": None,
            "normalized_answer": None,
            "correct": None,
            "explanation": parsed["explanation"],
        }
    normalized = normalize_answer_letter(parsed["predicted_answer"])
    if len(normalized) == 0:
        return {
            "response_status": "incorrect",
            "predicted_answer": parsed["predicted_answer"],
            "normalized_answer": normalized,
            "correct": False,
            "explanation": parsed["explanation"],
        }
    correct = normalized[0].lower() == str(ground_truth).lower()
    return {
        "response_status": "correct" if correct else "incorrect",
        "predicted_answer": parsed["predicted_answer"],
        "normalized_answer": normalized,
        "correct": correct,
        "explanation": parsed["explanation"],
    }


def load_jsonl_records(path: Path) -> list[dict]:
    """Load JSONL and ignore a trailing incomplete write."""
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open(encoding="utf-8") as file:
        lines = file.readlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
        if isinstance(item, dict):
            records.append(item)
    return records


def load_experiment(experiment_dir: Path) -> dict | None:
    config_path = experiment_dir / "config.json"
    results_path = experiment_dir / "results.jsonl"
    if not config_path.exists():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    records = load_jsonl_records(results_path)
    return {
        "experiment_id": config.get("experiment_id", experiment_dir.name),
        "path": str(experiment_dir),
        "config": config,
        "records": records,
    }


def list_experiments(experiments_root: Path | None = None) -> list[dict]:
    root = Path(experiments_root) if experiments_root is not None else EXPERIMENTS_ROOT
    if not root.exists():
        return []
    experiments = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        loaded = load_experiment(path)
        if loaded is not None:
            experiments.append(loaded)
    return experiments


def latest_records_by_observation(records: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for record in records:
        observation = record.get("observation_id")
        if observation:
            latest[observation] = record
    return latest


def unique_prediction_records(records: list[dict]) -> list[dict]:
    """Keep one completed record per observation, preferring the latest persisted attempt."""
    completed = [record for record in records if record.get("response_status") != "in_flight"]
    return list(latest_records_by_observation(completed).values())


def originating_prediction_id(record: dict) -> str:
    return record.get("originating_result_id") or record.get("result_id")


def filter_records_for_comparison(
    records: list[dict],
    observation_ids: set[str] | None = None,
) -> list[dict]:
    selected = unique_prediction_records(records)
    if observation_ids is None:
        return selected
    return [record for record in selected if record.get("observation_id") in observation_ids]


def common_observation_ids(experiments: list[dict]) -> set[str]:
    """Return observations successfully scored in every selected experiment."""
    if not experiments:
        return set()
    sets = []
    for experiment in experiments:
        ids = {
            record["observation_id"]
            for record in unique_prediction_records(experiment["records"])
            if record.get("observation_id") and record.get("response_status") in SCORED_STATUSES
        }
        sets.append(ids)
    common = sets[0]
    for item in sets[1:]:
        common &= item
    return common


def _accuracy(correct: int, scored: int) -> float | None:
    if scored == 0:
        return None
    return correct / scored


def summarize_records(records: list[dict], selected_count: int | None = None) -> dict:
    unique = unique_prediction_records(records)
    attempted = len(unique)
    correct = sum(1 for record in unique if record.get("response_status") == "correct")
    incorrect = sum(1 for record in unique if record.get("response_status") == "incorrect")
    invalid = sum(1 for record in unique if record.get("response_status") == "invalid")
    failed = sum(1 for record in unique if record.get("response_status") == "api_failure")
    missing = sum(1 for record in unique if record.get("response_status") == "missing_input")
    scored = correct + incorrect
    selected = selected_count if selected_count is not None else attempted
    strict_denominator = scored + invalid
    return {
        "selected": selected,
        "attempted": attempted,
        "scored": scored,
        "correct": correct,
        "incorrect": incorrect,
        "invalid": invalid,
        "api_failure": failed,
        "missing_input": missing,
        "coverage": (scored / selected) if selected else None,
        "benchmark_accuracy": _accuracy(correct, scored),
        "strict_accuracy": _accuracy(correct, strict_denominator),
    }


def _task_records(records: list[dict], task: str) -> list[dict]:
    return [record for record in records if record.get("task") == task]


def _perception_records(records: list[dict], category_name: str) -> list[dict]:
    return [
        record
        for record in records
        if record.get("task") == "perception" and record.get("perception_category") == category_name
    ]


def task_accuracy(records: list[dict], column: str, key: str) -> float | None:
    if column in PERCEPTION_COUNTS:
        subset = _perception_records(records, key)
    else:
        subset = _task_records(records, key)
    scored = [record for record in subset if record.get("response_status") in SCORED_STATUSES]
    correct = sum(1 for record in scored if record.get("response_status") == "correct")
    return _accuracy(correct, len(scored))


def category_accuracy(records: list[dict], category: str) -> float | None:
    tasks = CATEGORY_TASKS[category]
    subset = [record for record in records if record.get("task") in tasks]
    scored = [record for record in subset if record.get("response_status") in SCORED_STATUSES]
    correct = sum(1 for record in scored if record.get("response_status") == "correct")
    return _accuracy(correct, len(scored))


def experiment_summary_row(
    experiment: dict,
    observation_ids: set[str] | None = None,
) -> dict:
    config = experiment["config"]
    original_records = filter_records_for_comparison(experiment["records"])
    selected = len(config.get("selected_observation_ids") or [])
    original = summarize_records(original_records, selected_count=selected)
    records = filter_records_for_comparison(experiment["records"], observation_ids)
    summary = summarize_records(records)
    complete = selected > 0 and original["attempted"] == selected and original["scored"] == selected
    return {
        "experiment_id": experiment["experiment_id"],
        "model": config.get("model"),
        "configuration": config.get("configuration"),
        "perception_accuracy": category_accuracy(records, "Perception"),
        "reasoning_accuracy": category_accuracy(records, "Reasoning"),
        "prediction_accuracy": category_accuracy(records, "Prediction"),
        "decision_accuracy": category_accuracy(records, "Decision"),
        "overall_accuracy": summary["benchmark_accuracy"],
        "scored": summary["scored"],
        "selected": selected,
        "coverage": original["coverage"],
        "invalid": summary["invalid"],
        "complete": complete,
        "scope": "complete" if complete else "partial",
    }


def detailed_benchmark_row(
    experiment: dict,
    observation_ids: set[str] | None = None,
) -> dict:
    records = filter_records_for_comparison(experiment["records"], observation_ids)
    row = {
        "experiment_id": experiment["experiment_id"],
        "model": experiment["config"].get("model"),
        "configuration": experiment["config"].get("configuration"),
        "source": "experiment",
    }
    for column, key in TASK_COLUMNS:
        row[column] = task_accuracy(records, column, key)
    summary = summarize_records(records)
    row["Overall"] = summary["benchmark_accuracy"]
    return row


def efficiency_row(experiment: dict, observation_ids: set[str] | None = None) -> dict:
    records = unique_prediction_records(experiment["records"])
    if observation_ids is not None:
        records = [record for record in records if record.get("observation_id") in observation_ids]
    summary = summarize_records(records, selected_count=len(records) or None)
    actual_calls = [
        record
        for record in records
        if not record.get("reused")
        and record.get("response_status") not in {"missing_input", "ambiguous", "in_flight"}
    ]
    reused = [record for record in records if record.get("reused")]
    input_tokens = [
        record.get("input_tokens") for record in actual_calls if record.get("input_tokens")
    ]
    output_tokens = [
        record.get("output_tokens") for record in actual_calls if record.get("output_tokens")
    ]
    latencies = [
        record.get("latency_seconds")
        for record in actual_calls
        if record.get("latency_seconds") is not None
    ]
    underlying_costs = [
        cost for record in records if (cost := estimated_cost_for_record(record)) is not None
    ]
    incremental_costs = [
        cost for record in actual_calls if (cost := estimated_cost_for_record(record)) is not None
    ]
    evaluated = summary["scored"]
    incremental = sum(incremental_costs) if incremental_costs else None
    return {
        "experiment_id": experiment["experiment_id"],
        "model": experiment["config"].get("model"),
        "configuration": experiment["config"].get("configuration"),
        "accuracy": summary["benchmark_accuracy"],
        "actual_llm_calls": len(actual_calls),
        "reused_predictions": len(reused),
        "input_tokens": sum(input_tokens) if input_tokens else None,
        "output_tokens": sum(output_tokens) if output_tokens else None,
        "mean_latency_seconds": (sum(latencies) / len(latencies)) if latencies else None,
        "underlying_estimated_cost_usd": sum(underlying_costs) if underlying_costs else None,
        "incremental_estimated_cost_usd": incremental if actual_calls else 0.0,
        "estimated_cost_per_evaluated_observation": (
            (incremental / evaluated) if incremental is not None and evaluated else None
        ),
    }


def load_published_results(path: Path | None = None) -> dict:
    results_path = Path(path) if path is not None else PUBLISHED_RESULTS_PATH
    return json.loads(results_path.read_text(encoding="utf-8"))


def published_benchmark_rows(path: Path | None = None) -> list[dict]:
    payload = load_published_results(path)
    rows = []
    for item in payload["results"]:
        row = {
            "experiment_id": item["label"],
            "model": item["model"],
            "configuration": item["configuration"],
            "source": "published_reference",
        }
        row.update(item["scores"])
        rows.append(row)
    return rows


def rows_to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def compatible_experiments(experiments: list[dict]) -> list[dict]:
    """Return the shared research result pool. Historical purpose metadata is ignored."""
    return experiments


def dataset_revision_compatible(experiments: list[dict]) -> bool:
    fingerprints = {
        item["config"].get("dataset_fingerprint")
        for item in experiments
        if item["config"].get("dataset_fingerprint")
    }
    return len(fingerprints) <= 1


def evaluation_rules_compatible(experiments: list[dict]) -> bool:
    versions = {
        item["config"].get("evaluation_version")
        for item in experiments
        if item["config"].get("evaluation_version")
    }
    return len(versions) <= 1


def record_observation_id(record: dict) -> str | None:
    if record.get("observation_id"):
        return str(record["observation_id"])
    task = record.get("task")
    index = record.get("original_index")
    if task is None or index is None:
        return None
    return observation_id(str(task), int(index))


def _model_label(model: str | None, config: dict | None = None) -> str:
    if config and config.get("model_display_name"):
        return str(config["model_display_name"])
    if model in MODELS:
        return MODELS[model]
    return str(model or "unknown")


def _settings_signature(config: dict) -> tuple:
    return (
        config.get("dataset_fingerprint"),
        config.get("evaluation_version"),
        json.dumps(config.get("inference_parameters") or {}, sort_keys=True),
    )


def _percent(value: float | None) -> float | None:
    if value is None:
        return None
    return value * 100


def complementarity_metrics(
    pairs: list[tuple[bool, bool, bool | None]],
    include_multimodal: bool,
) -> dict:
    """Compute paired complementarity metrics from unrounded correctness flags."""
    count = len(pairs)
    if count == 0:
        return {
            "common_observations": 0,
            "numerical": None,
            "visual": None,
            "both_correct": None,
            "numerical_only": None,
            "visual_only": None,
            "neither_correct": None,
            "oracle": None,
            "multimodal": None,
            "oracle_gap": None,
        }
    numerical = sum(1 for item in pairs if item[0]) / count
    visual = sum(1 for item in pairs if item[1]) / count
    both_correct = sum(1 for item in pairs if item[0] and item[1]) / count
    numerical_only = sum(1 for item in pairs if item[0] and not item[1]) / count
    visual_only = sum(1 for item in pairs if (not item[0]) and item[1]) / count
    neither_correct = sum(1 for item in pairs if (not item[0]) and (not item[1])) / count
    oracle = sum(1 for item in pairs if item[0] or item[1]) / count
    multimodal = None
    oracle_gap = None
    if include_multimodal:
        multimodal = sum(1 for item in pairs if item[2]) / count
        oracle_gap = oracle - multimodal
    return {
        "common_observations": count,
        "numerical": numerical,
        "visual": visual,
        "both_correct": both_correct,
        "numerical_only": numerical_only,
        "visual_only": visual_only,
        "neither_correct": neither_correct,
        "oracle": oracle,
        "multimodal": multimodal,
        "oracle_gap": oracle_gap,
    }


def _complementarity_row(
    model_label: str,
    metrics: dict,
    task_name: str | None = None,
) -> dict:
    row = {"Model": model_label}
    if task_name is not None:
        row["Task"] = task_name
    row.update(
        {
            "Common observations": metrics["common_observations"],
            "Numerical (%)": _percent(metrics["numerical"]),
            "Visual (%)": _percent(metrics["visual"]),
            "Both correct (%)": _percent(metrics["both_correct"]),
            "Numerical only (%)": _percent(metrics["numerical_only"]),
            "Visual only (%)": _percent(metrics["visual_only"]),
            "Neither correct (%)": _percent(metrics["neither_correct"]),
            "Oracle (%)": _percent(metrics["oracle"]),
            "Multimodal (%)": _percent(metrics["multimodal"]),
            "Oracle gap (pp)": _percent(metrics["oracle_gap"]),
        }
    )
    return row


def _observation_in_task(record: dict, column: str, key: str) -> bool:
    if column in PERCEPTION_COUNTS:
        return record.get("task") == "perception" and record.get("perception_category") == key
    return record.get("task") == key


def _collect_configuration_predictions(
    experiments: list[dict],
    configuration: str,
    observation_ids: set[str] | None,
) -> tuple[dict[str, dict], list[str]]:
    grouped: dict[str, list[dict]] = {}
    for experiment in experiments:
        if experiment["config"].get("configuration") != configuration:
            continue
        records = unique_prediction_records(experiment["records"])
        for record in records:
            observation = record_observation_id(record)
            if observation is None:
                continue
            if observation_ids is not None and observation not in observation_ids:
                continue
            grouped.setdefault(observation, []).append(record)

    selected: dict[str, dict] = {}
    conflicts: list[str] = []
    for observation, records in grouped.items():
        origins = {originating_prediction_id(record) for record in records}
        if len(origins) > 1:
            conflicts.append(
                f"Conflicting {configuration} predictions for {observation}. Select one experiment."
            )
            continue
        statuses = {record.get("response_status") for record in records}
        if len(statuses) > 1:
            conflicts.append(
                f"Conflicting {configuration} predictions for {observation}. Select one experiment."
            )
            continue
        selected[observation] = records[0]
    return selected, conflicts


def _paired_observations(
    numerical: dict[str, dict],
    visual: dict[str, dict],
    multimodal: dict[str, dict] | None,
) -> tuple[list[tuple[str, dict, bool, bool, bool | None]], int]:
    candidate_ids = set(numerical) | set(visual)
    if multimodal is not None:
        candidate_ids |= set(multimodal)
    paired = []
    for observation in sorted(candidate_ids):
        numerical_record = numerical.get(observation)
        visual_record = visual.get(observation)
        multimodal_record = None if multimodal is None else multimodal.get(observation)
        if (
            numerical_record is None
            or visual_record is None
            or numerical_record.get("response_status") not in SCORED_STATUSES
            or visual_record.get("response_status") not in SCORED_STATUSES
        ):
            continue
        if multimodal is not None and (
            multimodal_record is None
            or multimodal_record.get("response_status") not in SCORED_STATUSES
        ):
            continue
        paired.append(
            (
                observation,
                numerical_record,
                numerical_record.get("response_status") == "correct",
                visual_record.get("response_status") == "correct",
                None
                if multimodal is None
                else multimodal_record.get("response_status") == "correct",
            )
        )
    excluded = len(candidate_ids) - len(paired)
    return paired, excluded


def modality_complementarity(
    experiments: list[dict],
    observation_ids: set[str] | None = None,
) -> dict:
    """Pair Numerical, Visual, and optional Multimodal predictions by observation identity."""
    result = {
        "overall_rows": [],
        "task_rows": [],
        "excluded": [],
        "conflicts": [],
        "messages": [],
    }
    if not experiments:
        result["messages"].append(
            "Select Numerical and Visual experiments for the same model to compute "
            "modality complementarity."
        )
        return result

    by_model: dict[str, list[dict]] = {}
    for experiment in experiments:
        model = experiment["config"].get("model")
        if not model:
            continue
        by_model.setdefault(model, []).append(experiment)

    comparable = False
    for model, model_experiments in by_model.items():
        signatures = {_settings_signature(item["config"]) for item in model_experiments}
        label = _model_label(model, model_experiments[0]["config"])
        if len(signatures) > 1:
            result["messages"].append(
                f"{label} experiments use incompatible dataset revisions, evaluation "
                "rules, or inference settings."
            )
            continue
        configurations = {item["config"].get("configuration") for item in model_experiments}
        if "numerical" not in configurations or "visual" not in configurations:
            result["messages"].append(
                f"{label} requires selected Numerical and Visual experiments."
            )
            continue

        numerical, numerical_conflicts = _collect_configuration_predictions(
            model_experiments, "numerical", observation_ids
        )
        visual, visual_conflicts = _collect_configuration_predictions(
            model_experiments, "visual", observation_ids
        )
        include_multimodal = "multimodal" in configurations
        multimodal = None
        multimodal_conflicts: list[str] = []
        if include_multimodal:
            multimodal, multimodal_conflicts = _collect_configuration_predictions(
                model_experiments, "multimodal", observation_ids
            )
        conflicts = numerical_conflicts + visual_conflicts + multimodal_conflicts
        if conflicts:
            result["conflicts"].extend(f"{label}: {item}" for item in conflicts)
            continue

        paired, excluded = _paired_observations(numerical, visual, multimodal)
        result["excluded"].append({"model": label, "excluded_observations": excluded})
        flags = [(item[2], item[3], item[4]) for item in paired]
        metrics = complementarity_metrics(flags, include_multimodal)
        result["overall_rows"].append(_complementarity_row(label, metrics))
        comparable = True
        for column, key in TASK_COLUMNS:
            task_flags = [
                (item[2], item[3], item[4])
                for item in paired
                if _observation_in_task(item[1], column, key)
            ]
            task_metrics = complementarity_metrics(task_flags, include_multimodal)
            result["task_rows"].append(
                _complementarity_row(label, task_metrics, TASK_DISPLAY_NAMES[column])
            )

    if not comparable and not result["messages"] and not result["conflicts"]:
        result["messages"].append(
            "Select Numerical and Visual experiments for the same model to compute "
            "modality complementarity."
        )
    return result
