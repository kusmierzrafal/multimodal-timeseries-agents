"""Experiment selection, persistence, reuse, and execution."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from inference import (
    CONFIGURATION_LABELS,
    INFERENCE_PARAMETERS,
    MODELS,
    OUTPUT_TOKEN_SCENARIOS,
    PROJECT_ROOT,
    TOKEN_CACHE_PATH,
    TOKENIZER_NAME,
    configuration_needs_image,
    credentials_ready,
    estimate_input_cost,
    estimate_output_cost,
    estimate_request_cost,
    estimated_cost_for_record,
    flush_tracing,
    input_billing_kind,
    input_fingerprint,
    is_systemic_api_error,
    load_observation_chart,
    missing_credential_names,
    prepare_configuration_input,
    run_model_request,
    sha256_bytes,
    sha256_text,
    utc_now,
)
from results import (
    EXPERIMENTS_ROOT,
    evaluate_prediction,
    ground_truth_answer,
    list_experiments,
    load_experiment,
    load_jsonl_records,
    observation_id,
)
from tsrbench import (
    TASK_BY_NAME,
    TASKS,
    chart_path_for_task,
    load_task,
    observation_domain,
)

EVALUATION_VERSION = "tsrbench-safe-json-v1"
INPUT_PREPARATION_VERSION = "numerical-visual-multimodal-v2"
LOCK_NAME = ".execution.lock"
GLOBAL_LOCK_NAME = ".execution.lock"
DEFAULT_MAX_WORKERS = 3
MIN_MAX_WORKERS = 1
MAX_MAX_WORKERS = 20
REUSABLE_STATUSES = {"correct", "incorrect", "invalid"}
AMBIGUOUS_ERROR_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
    "502",
    "503",
    "504",
)


class PersistenceError(RuntimeError):
    """Raised when a completed result cannot be saved."""


class ExperimentLockError(RuntimeError):
    """Raised when an experiment is already running."""


def dataset_fingerprint(dataset_root: Path | None = None) -> str:
    hasher_parts = []
    root = (
        Path(dataset_root)
        if dataset_root is not None
        else PROJECT_ROOT / "data" / "raw" / "tsrbench"
    )
    for item in TASKS:
        path = root / item["relative_path"]
        if path.exists():
            hasher_parts.append(f"{item['task']}:{sha256_bytes(path.read_bytes())}")
        else:
            hasher_parts.append(f"{item['task']}:missing")
    return sha256_text("\n".join(hasher_parts))


def git_state() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        dirty = bool(status.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = None
    return {"git_commit": commit, "working_tree_dirty": dirty}


def list_observations(
    *,
    category: str = "All",
    task: str = "All",
    domain: str = "All",
    dataset_root: Path | None = None,
) -> list[dict]:
    selected = []
    for item in TASKS:
        if category != "All" and item["category"] != category:
            continue
        if task != "All" and item["task"] != task:
            continue
        records = load_task(item["task"], dataset_root)
        for index, record in enumerate(records):
            record_domain = observation_domain(record)
            if domain != "All" and record_domain != domain:
                continue
            selected.append(
                {
                    "observation_id": observation_id(item["task"], index),
                    "category": item["category"],
                    "task": item["task"],
                    "domain": record_domain,
                    "original_index": index,
                    "perception_category": record.get("category")
                    if item["task"] == "perception"
                    else None,
                    "record": record,
                }
            )
    return selected


def select_observations(
    observations: list[dict],
    *,
    limit: int | None = None,
    seed: int = 0,
) -> list[dict]:
    ordered = sorted(observations, key=lambda item: item["observation_id"])
    if limit is None or limit >= len(ordered):
        return ordered
    sampler = random.Random(seed)
    chosen = sampler.sample(ordered, limit)
    return sorted(chosen, key=lambda item: item["observation_id"])


def experiment_directory(experiment_id: str, experiments_root: Path | None = None) -> Path:
    root = Path(experiments_root) if experiments_root is not None else EXPERIMENTS_ROOT
    return root / experiment_id


def new_experiment_id(model: str, configuration: str) -> str:
    stamp = utc_now().replace("-", "").replace(":", "").replace("T", "_").replace("Z", "")
    short = "luna" if model == "gpt-6-luna" else "terra"
    return f"{stamp}_{short}_{configuration}_{uuid.uuid4().hex[:8]}"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
    except OSError as exc:
        raise PersistenceError(f"Failed to persist result: {exc}") from exc


def clamp_max_workers(value: int | None) -> int:
    if value is None:
        return DEFAULT_MAX_WORKERS
    return max(MIN_MAX_WORKERS, min(int(value), MAX_MAX_WORKERS))


def pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        result = subprocess.run(
            ["ps", "-o", "state=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return True
    state = result.stdout.strip()
    if not state:
        return result.returncode != 0
    return "Z" not in state


def acquire_lock(lock_path: Path, message: str) -> Path:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            recorded = int(lock_path.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            recorded = 0
        if not pid_is_running(recorded):
            lock_path.unlink(missing_ok=True)
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ExperimentLockError(message) from exc
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(str(os.getpid()))
    return lock_path


def acquire_experiment_lock(experiment_dir: Path) -> Path:
    return acquire_lock(experiment_dir / LOCK_NAME, "This experiment is already running.")


def acquire_global_lock(experiments_root: Path | None = None) -> Path:
    root = Path(experiments_root) if experiments_root is not None else EXPERIMENTS_ROOT
    return acquire_lock(
        root / GLOBAL_LOCK_NAME,
        "Another experiment is already running in this local application.",
    )


def release_lock(lock_path: Path) -> None:
    if lock_path.exists():
        lock_path.unlink()


def create_experiment(
    *,
    model: str,
    configuration: str,
    reuse_existing: bool,
    selected: list[dict],
    filters: dict,
    experiments_root: Path | None = None,
    dataset_root: Path | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> dict:
    experiment_id = new_experiment_id(model, configuration)
    directory = experiment_directory(experiment_id, experiments_root)
    directory.mkdir(parents=True, exist_ok=False)
    git = git_state()
    config = {
        "experiment_id": experiment_id,
        "created_at": utc_now(),
        "model": model,
        "model_display_name": MODELS[model],
        "model_version": model,
        "configuration": configuration,
        "configuration_label": CONFIGURATION_LABELS[configuration],
        "inference_parameters": INFERENCE_PARAMETERS,
        "filters": filters,
        "selected_observation_ids": [item["observation_id"] for item in selected],
        "dataset_fingerprint": dataset_fingerprint(dataset_root),
        "git_commit": git["git_commit"],
        "working_tree_dirty": git["working_tree_dirty"],
        "input_preparation_version": INPUT_PREPARATION_VERSION,
        "evaluation_version": EVALUATION_VERSION,
        "reuse_existing_results": reuse_existing,
        "max_workers": clamp_max_workers(max_workers),
        "status": "created",
    }
    write_json(directory / "config.json", config)
    (directory / "results.jsonl").touch()
    return {"experiment_id": experiment_id, "path": directory, "config": config}


def launch_experiment(
    *,
    model: str,
    configuration: str,
    reuse_existing: bool,
    selected: list[dict],
    filters: dict,
    experiments_root: Path | None = None,
    dataset_root: Path | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
    client: object | None = None,
    enable_tracing: bool = True,
    charts_root: Path | None = None,
    progress_callback=None,
    retry_ambiguous: bool = False,
) -> dict:
    """Acquire the execution lock, then create and run one experiment."""
    global_lock = acquire_global_lock(experiments_root)
    try:
        experiment = create_experiment(
            model=model,
            configuration=configuration,
            reuse_existing=reuse_existing,
            selected=selected,
            filters=filters,
            experiments_root=experiments_root,
            dataset_root=dataset_root,
            max_workers=max_workers,
        )
        return run_experiment(
            experiment["path"],
            selected,
            client=client,
            enable_tracing=enable_tracing,
            charts_root=charts_root,
            experiments_root=experiments_root,
            progress_callback=progress_callback,
            retry_ambiguous=retry_ambiguous,
            max_workers=max_workers,
            global_lock=global_lock,
        )
    finally:
        release_lock(global_lock)


def update_experiment_status(experiment_dir: Path, status: str) -> None:
    config_path = experiment_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["status"] = status
    write_json(config_path, config)


def completed_observation_ids(experiment_dir: Path) -> set[str]:
    records = load_jsonl_records(experiment_dir / "results.jsonl")
    return {
        record["observation_id"]
        for record in records
        if record.get("observation_id") and record.get("response_status") != "in_flight"
    }


def load_result_index(experiments_root: Path | None = None) -> dict[str, list[dict]]:
    """Index fresh historical predictions by input fingerprint for one operation."""
    index: dict[str, list[dict]] = {}
    for experiment in list_experiments(experiments_root):
        if experiment["config"].get("evaluation_version") != EVALUATION_VERSION:
            continue
        for record in experiment["records"]:
            if record.get("reused"):
                continue
            fingerprint = record.get("input_hash")
            if not fingerprint:
                continue
            index.setdefault(fingerprint, []).append(record)
    for records in index.values():
        records.sort(key=lambda item: (item.get("timestamp") or "", item.get("result_id") or ""))
    return index


def _visible_fresh_records(
    records: list[dict],
    *,
    current_experiment_id: str | None = None,
    current_observation_id: str | None = None,
) -> list[dict]:
    completed = {
        (record.get("experiment_id"), record.get("observation_id"))
        for record in records
        if record.get("response_status") != "in_flight"
    }
    visible = []
    for record in records:
        if record.get("response_status") == "in_flight":
            key = (record.get("experiment_id"), record.get("observation_id"))
            if key in completed:
                continue
            if (
                current_experiment_id
                and record.get("experiment_id") == current_experiment_id
                and (
                    current_observation_id is None
                    or record.get("observation_id") == current_observation_id
                )
            ):
                continue
        visible.append(record)
    return visible


def matching_fresh_records(
    fingerprint: str,
    *,
    experiments_root: Path | None = None,
    result_index: dict[str, list[dict]] | None = None,
    current_experiment_id: str | None = None,
    current_observation_id: str | None = None,
) -> list[dict]:
    index = result_index if result_index is not None else load_result_index(experiments_root)
    return _visible_fresh_records(
        index.get(fingerprint, []),
        current_experiment_id=current_experiment_id,
        current_observation_id=current_observation_id,
    )


def find_reusable_result(
    fingerprint: str,
    *,
    experiments_root: Path | None = None,
    result_index: dict[str, list[dict]] | None = None,
    current_experiment_id: str | None = None,
    current_observation_id: str | None = None,
) -> dict | None:
    """Return the earliest compatible completed prediction.

    Correct, incorrect, and invalid model responses are reusable. Failed
    requests are never reused. Historical purpose metadata is ignored.
    If several compatible fresh results exist, the earliest timestamp wins,
    then the smallest result ID.
    """
    candidates = [
        record
        for record in matching_fresh_records(
            fingerprint,
            experiments_root=experiments_root,
            result_index=result_index,
            current_experiment_id=current_experiment_id,
            current_observation_id=current_observation_id,
        )
        if record.get("response_status") in REUSABLE_STATUSES
        and record.get("raw_response") is not None
    ]
    if not candidates:
        return None
    return candidates[0]


def is_safe_technical_failure(record: dict) -> bool:
    if record.get("response_status") != "api_failure":
        return False
    if record.get("raw_response") is not None:
        return False
    if record.get("provider_request_id"):
        return False
    if record.get("input_tokens") or record.get("output_tokens"):
        return False
    error = f"{record.get('error_type') or ''} {record.get('error') or ''}".lower()
    return not any(marker in error for marker in AMBIGUOUS_ERROR_MARKERS)


def classify_observation_reuse(
    *,
    fingerprint: str,
    observation_id: str,
    experiments_root: Path | None = None,
    result_index: dict[str, list[dict]] | None = None,
    current_experiment_id: str | None = None,
) -> dict:
    reusable = find_reusable_result(
        fingerprint,
        experiments_root=experiments_root,
        result_index=result_index,
        current_experiment_id=current_experiment_id,
        current_observation_id=observation_id,
    )
    if reusable is not None:
        return {"kind": "reusable", "record": reusable}
    attempts = matching_fresh_records(
        fingerprint,
        experiments_root=experiments_root,
        result_index=result_index,
        current_experiment_id=current_experiment_id,
        current_observation_id=observation_id,
    )
    if attempts:
        latest = attempts[-1]
        if is_safe_technical_failure(latest):
            return {"kind": "retryable", "record": latest}
        return {"kind": "ambiguous", "record": latest}
    return {"kind": "new", "record": None}


def _base_record(
    *,
    experiment_id: str,
    observation: dict,
    model: str,
    configuration: str,
    fingerprint: str,
    chart_path: Path | None,
    image_jpeg: bytes | None,
) -> dict:
    return {
        "result_id": uuid.uuid4().hex,
        "experiment_id": experiment_id,
        "observation_id": observation["observation_id"],
        "category": observation["category"],
        "task": observation["task"],
        "domain": observation["domain"],
        "original_index": observation["original_index"],
        "perception_category": observation.get("perception_category"),
        "model_requested": model,
        "model_returned": None,
        "configuration": configuration,
        "inference_parameters": INFERENCE_PARAMETERS,
        "input_hash": fingerprint,
        "timestamp": utc_now(),
        "predicted_answer": None,
        "ground_truth": None,
        "correct": None,
        "response_status": None,
        "raw_response": None,
        "explanation": None,
        "input_tokens": None,
        "output_tokens": None,
        "cached_input_tokens": None,
        "cache_write_tokens": None,
        "reasoning_tokens": None,
        "latency_seconds": None,
        "estimated_cost_usd": None,
        "provider_request_id": None,
        "langfuse_trace_id": None,
        "tracing_error": None,
        "error": None,
        "chart_path": str(chart_path) if chart_path is not None else None,
        "image_sha256": sha256_bytes(image_jpeg) if image_jpeg is not None else None,
        "reused": False,
        "originating_result_id": None,
        "originating_experiment_id": None,
    }


def execute_observation(
    *,
    experiment_id: str,
    observation: dict,
    model: str,
    configuration: str,
    reuse_existing: bool,
    experiments_root: Path | None = None,
    charts_root: Path | None = None,
    client: object | None = None,
    enable_tracing: bool = True,
    retry_ambiguous: bool = False,
    result_index: dict[str, list[dict]] | None = None,
) -> dict:
    record = observation["record"]
    task = observation["task"]
    index = observation["original_index"]
    chart_path = chart_path_for_task(task, index, charts_root)
    image_jpeg = load_observation_chart(task, index, charts_root)
    prepared = prepare_configuration_input(record, task, configuration, image_jpeg)
    fingerprint = input_fingerprint(
        model=model,
        configuration=configuration,
        task=task,
        observation_index=index,
        prompt=prepared["prompt"],
        image_jpeg=image_jpeg if configuration_needs_image(configuration) else None,
    )
    result = _base_record(
        experiment_id=experiment_id,
        observation=observation,
        model=model,
        configuration=configuration,
        fingerprint=fingerprint,
        chart_path=chart_path if configuration_needs_image(configuration) else None,
        image_jpeg=image_jpeg if configuration_needs_image(configuration) else None,
    )
    if configuration_needs_image(configuration) and (
        image_jpeg is None or prepared.get("messages") is None
    ):
        result["response_status"] = "missing_input"
        result["error"] = "Persisted JPEG chart is missing."
        result["ground_truth"] = ground_truth_answer(record, task)
        return result

    if reuse_existing:
        classification = classify_observation_reuse(
            fingerprint=fingerprint,
            observation_id=observation["observation_id"],
            experiments_root=experiments_root,
            result_index=result_index,
            current_experiment_id=experiment_id,
        )
        reused = classification["record"] if classification["kind"] == "reusable" else None
        if reused is not None:
            scored = evaluate_prediction(
                reused.get("raw_response"), ground_truth_answer(record, task)
            )
            result.update(
                {
                    "model_returned": reused.get("model_returned"),
                    "timestamp": utc_now(),
                    "predicted_answer": scored["predicted_answer"],
                    "ground_truth": ground_truth_answer(record, task),
                    "correct": scored["correct"],
                    "response_status": scored["response_status"],
                    "raw_response": reused.get("raw_response"),
                    "explanation": scored["explanation"],
                    "input_tokens": reused.get("input_tokens"),
                    "output_tokens": reused.get("output_tokens"),
                    "cached_input_tokens": reused.get("cached_input_tokens"),
                    "cache_write_tokens": reused.get("cache_write_tokens"),
                    "reasoning_tokens": reused.get("reasoning_tokens"),
                    "latency_seconds": reused.get("latency_seconds"),
                    "estimated_cost_usd": estimated_cost_for_record(reused),
                    "provider_request_id": reused.get("provider_request_id"),
                    "langfuse_trace_id": reused.get("langfuse_trace_id"),
                    "reused": True,
                    "originating_result_id": reused.get("result_id"),
                    "originating_experiment_id": reused.get("experiment_id"),
                }
            )
            return result
        if classification["kind"] == "ambiguous" and not retry_ambiguous:
            result["response_status"] = "ambiguous"
            result["error"] = (
                "Previous request outcome or billing status is ambiguous. "
                "Retry requires explicit confirmation."
            )
            result["ground_truth"] = ground_truth_answer(record, task)
            return result

    metadata = {
        "experiment_id": experiment_id,
        "observation_id": observation["observation_id"],
        "category": observation["category"],
        "task": task,
        "domain": observation["domain"],
        "original_index": index,
        "configuration": configuration,
        "model": model,
        "inference_parameters": {
            "reasoning_effort": INFERENCE_PARAMETERS["reasoning_effort"],
            "response_format": INFERENCE_PARAMETERS["response_format"]["type"],
        },
        "chart_path": str(chart_path) if configuration_needs_image(configuration) else None,
        "image_sha256": result["image_sha256"],
        "prompt_sha256": sha256_text(prepared["prompt"]),
    }
    estimate = estimate_request_cost(
        model,
        prepared["prompt"],
        configuration_needs_image(configuration),
        image_jpeg=image_jpeg if configuration_needs_image(configuration) else None,
    )
    api_result = run_model_request(
        model=model,
        messages=prepared["messages"],
        metadata=metadata,
        client=client,
        enable_tracing=enable_tracing,
        estimated_tokens=estimate.get("estimated_input_tokens") or 1,
    )
    result["timestamp"] = api_result["timestamp"]
    result["latency_seconds"] = api_result["latency_seconds"]
    result["langfuse_trace_id"] = api_result["langfuse_trace_id"]
    result["tracing_error"] = api_result["tracing_error"]
    result["ground_truth"] = ground_truth_answer(record, task)
    if not api_result["ok"]:
        result["response_status"] = "api_failure"
        result["error"] = api_result["error"]
        result["error_type"] = api_result["error_type"]
        return result

    usage = api_result["usage"]
    scored = evaluate_prediction(api_result["raw_response"], result["ground_truth"])
    result.update(
        {
            "model_returned": api_result["model_returned"],
            "predicted_answer": scored["predicted_answer"],
            "correct": scored["correct"],
            "response_status": scored["response_status"],
            "raw_response": api_result["raw_response"],
            "explanation": scored["explanation"],
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "cached_input_tokens": usage.get("cached_input_tokens"),
            "cache_write_tokens": usage.get("cache_write_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens"),
            "estimated_cost_usd": api_result["estimated_cost_usd"],
            "provider_request_id": api_result["provider_request_id"],
        }
    )
    return result


def persist_result(experiment_dir: Path, record: dict) -> None:
    append_jsonl(experiment_dir / "results.jsonl", record)


def charts_fingerprint(charts_root: Path | None = None) -> str:
    root = Path(charts_root) if charts_root is not None else PROJECT_ROOT / "data" / "charts"
    parts = []
    if root.exists():
        for path in sorted(root.rglob("*.jpg")):
            stat = path.stat()
            parts.append(f"{path.relative_to(root)}:{stat.st_size}:{int(stat.st_mtime_ns)}")
    return sha256_text("\n".join(parts))


def token_cache_key(
    *,
    dataset_root: Path | None = None,
    charts_root: Path | None = None,
) -> dict:
    return {
        "dataset_fingerprint": dataset_fingerprint(dataset_root),
        "charts_fingerprint": charts_fingerprint(charts_root),
        "input_preparation_version": INPUT_PREPARATION_VERSION,
        "tokenizer": TOKENIZER_NAME,
    }


def load_token_cache(cache_path: Path | None = None) -> dict:
    path = Path(cache_path) if cache_path is not None else TOKEN_CACHE_PATH
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_token_cache(payload: dict, cache_path: Path | None = None) -> None:
    path = Path(cache_path) if cache_path is not None else TOKEN_CACHE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def cached_observation_estimate(
    cache: dict,
    cache_key: dict,
    observation_id: str,
    configuration: str,
) -> dict | None:
    if cache.get("key") != cache_key:
        return None
    observations = cache.get("observations")
    if not isinstance(observations, dict):
        return None
    item = observations.get(observation_id)
    if not isinstance(item, dict):
        return None
    estimate = item.get(configuration)
    return estimate if isinstance(estimate, dict) else None


def store_observation_estimate(
    cache: dict,
    cache_key: dict,
    observation_id: str,
    configuration: str,
    estimate: dict,
) -> dict:
    if cache.get("key") != cache_key:
        cache = {"key": cache_key, "observations": {}}
    observations = cache.setdefault("observations", {})
    item = observations.setdefault(observation_id, {})
    item[configuration] = {
        "estimated_text_tokens": estimate.get("estimated_text_tokens"),
        "estimated_overhead_tokens": estimate.get("estimated_overhead_tokens"),
        "estimated_image_tokens": estimate.get("estimated_image_tokens"),
        "estimated_image_tokens_low": estimate.get("estimated_image_tokens_low"),
        "estimated_image_tokens_high": estimate.get("estimated_image_tokens_high"),
        "estimated_input_tokens": estimate.get("estimated_input_tokens"),
        "available": estimate.get("available"),
    }
    return cache


def plan_experiment(
    selected: list[dict],
    *,
    model: str,
    configuration: str,
    reuse_existing: bool,
    experiments_root: Path | None = None,
    charts_root: Path | None = None,
    dataset_root: Path | None = None,
    cache_path: Path | None = None,
    retry_ambiguous: bool = False,
) -> dict:
    reusable = 0
    retryable = 0
    ambiguous = 0
    missing_images = 0
    estimated_tokens = 0
    remaining_tokens = 0
    remaining_cost_low = 0.0
    remaining_cost_high = 0.0
    selected_cost_low = 0.0
    selected_cost_high = 0.0
    token_estimate_complete = True
    cache_key = token_cache_key(dataset_root=dataset_root, charts_root=charts_root)
    cache = load_token_cache(cache_path)
    cache_dirty = False
    needs_image = configuration_needs_image(configuration)
    result_index = load_result_index(experiments_root) if reuse_existing else None
    for observation in selected:
        image_jpeg = None
        if needs_image:
            image_jpeg = load_observation_chart(
                observation["task"], observation["original_index"], charts_root
            )
            if image_jpeg is None:
                missing_images += 1
                continue
        prepared = prepare_configuration_input(
            observation["record"],
            observation["task"],
            configuration,
            image_jpeg,
            encode_image=False,
        )
        fingerprint = input_fingerprint(
            model=model,
            configuration=configuration,
            task=observation["task"],
            observation_index=observation["original_index"],
            prompt=prepared["prompt"],
            image_jpeg=image_jpeg if needs_image else None,
        )
        classification = (
            classify_observation_reuse(
                fingerprint=fingerprint,
                observation_id=observation["observation_id"],
                experiments_root=experiments_root,
                result_index=result_index,
            )
            if reuse_existing
            else {"kind": "new"}
        )
        reused = classification["kind"] == "reusable"
        if reused:
            reusable += 1
        elif classification["kind"] == "retryable":
            retryable += 1
        elif classification["kind"] == "ambiguous":
            ambiguous += 1
        estimate = cached_observation_estimate(
            cache, cache_key, observation["observation_id"], configuration
        )
        if (
            estimate is None
            or estimate.get("estimated_input_tokens") is None
            or not estimate.get("available")
        ):
            estimate = estimate_request_cost(
                model,
                prepared["prompt"],
                needs_image,
                image_jpeg=image_jpeg,
            )
            cache = store_observation_estimate(
                cache,
                cache_key,
                observation["observation_id"],
                configuration,
                estimate,
            )
            cache_dirty = True
        if estimate.get("estimated_input_tokens") is None or not estimate.get("available"):
            token_estimate_complete = False
            continue
        estimated_tokens += estimate["estimated_input_tokens"]
        input_tokens = estimate["estimated_input_tokens"]
        image_low = estimate.get("estimated_image_tokens_low") or 0
        image_high = estimate.get("estimated_image_tokens_high") or 0
        image_central = estimate.get("estimated_image_tokens") or 0
        input_low = input_tokens - image_central + image_low
        input_high = input_tokens - image_central + image_high
        request_low = estimate_input_cost(
            model, input_low, billing=input_billing_kind(input_low)
        ) + estimate_output_cost(model, OUTPUT_TOKEN_SCENARIOS[0])
        request_high = estimate_input_cost(
            model, input_high, billing=input_billing_kind(input_high)
        ) + estimate_output_cost(model, OUTPUT_TOKEN_SCENARIOS[-1])
        selected_cost_low += request_low
        selected_cost_high += request_high
        execute_request = (not reused) and (
            classification["kind"] != "ambiguous" or retry_ambiguous
        )
        if execute_request:
            remaining_tokens += estimate["estimated_input_tokens"]
            remaining_cost_low += request_low
            remaining_cost_high += request_high
    if cache_dirty:
        save_token_cache(cache, cache_path)
    new_requests = len(selected) - reusable - retryable - ambiguous - missing_images
    remaining_available = token_estimate_complete and missing_images == 0
    executable = new_requests + retryable + (ambiguous if retry_ambiguous else 0)
    return {
        "selected": len(selected),
        "reusable": reusable,
        "retryable_failures": retryable,
        "ambiguous": ambiguous,
        "missing_images": missing_images,
        "new_requests": new_requests,
        "executable_requests": executable,
        "estimated_input_tokens": estimated_tokens if token_estimate_complete else None,
        "estimated_remaining_input_tokens": remaining_tokens if remaining_available else None,
        "estimated_cost_usd_low": selected_cost_low if remaining_available else None,
        "estimated_cost_usd_high": selected_cost_high if remaining_available else None,
        "estimated_remaining_expenditure_usd_low": (
            remaining_cost_low if remaining_available else None
        ),
        "estimated_remaining_expenditure_usd_high": (
            remaining_cost_high if remaining_available else None
        ),
        "estimate_notes": [
            f"Text tokens use tiktoken {TOKENIZER_NAME} as an approximation. "
            "tiktoken has no official gpt-6-luna or gpt-6.1-terra mapping.",
            "Request overhead is 59 tokens, calibrated from the real Numerical call.",
            "Image tokens are estimated separately from persisted JPEG dimensions. "
            "Official Luna and Terra image multipliers are unpublished.",
            "Output scenarios of 250 to 2,000 tokens include reasoning tokens.",
            "Primary remaining cost uses cache-write input rates at or above "
            "1,024 estimated input tokens, otherwise ordinary input rates.",
            "Cache reads across different observations are not assumed.",
            "Estimates do not trigger inference.",
        ],
    }


def observation_input_fingerprint(
    observation: dict,
    *,
    model: str,
    configuration: str,
    charts_root: Path | None = None,
) -> str | None:
    image_jpeg = None
    if configuration_needs_image(configuration):
        image_jpeg = load_observation_chart(
            observation["task"], observation["original_index"], charts_root
        )
        if image_jpeg is None:
            return None
    prepared = prepare_configuration_input(
        observation["record"],
        observation["task"],
        configuration,
        image_jpeg,
        encode_image=False,
    )
    return input_fingerprint(
        model=model,
        configuration=configuration,
        task=observation["task"],
        observation_index=observation["original_index"],
        prompt=prepared["prompt"],
        image_jpeg=image_jpeg if configuration_needs_image(configuration) else None,
    )


def _needs_api_request(
    observation: dict,
    *,
    model: str,
    configuration: str,
    reuse_existing: bool,
    retry_ambiguous: bool,
    experiments_root: Path | None,
    charts_root: Path | None,
    fingerprint: str | None = None,
    result_index: dict[str, list[dict]] | None = None,
    current_experiment_id: str | None = None,
) -> bool:
    resolved_fingerprint = (
        fingerprint
        if fingerprint is not None
        else observation_input_fingerprint(
            observation,
            model=model,
            configuration=configuration,
            charts_root=charts_root,
        )
    )
    if resolved_fingerprint is None:
        return False
    if not reuse_existing:
        return True
    classification = classify_observation_reuse(
        fingerprint=resolved_fingerprint,
        observation_id=observation["observation_id"],
        experiments_root=experiments_root,
        result_index=result_index,
        current_experiment_id=current_experiment_id,
    )
    if classification["kind"] == "reusable":
        return False
    if classification["kind"] == "ambiguous" and not retry_ambiguous:
        return False
    return True


def _in_flight_record(
    experiment_id: str,
    observation: dict,
    model: str,
    configuration: str,
    fingerprint: str,
) -> dict:
    return {
        "result_id": uuid.uuid4().hex,
        "experiment_id": experiment_id,
        "observation_id": observation["observation_id"],
        "category": observation["category"],
        "task": observation["task"],
        "domain": observation["domain"],
        "original_index": observation["original_index"],
        "model_requested": model,
        "configuration": configuration,
        "inference_parameters": INFERENCE_PARAMETERS,
        "input_hash": fingerprint,
        "timestamp": utc_now(),
        "response_status": "in_flight",
        "raw_response": None,
        "reused": False,
    }


def _worker_failure_record(
    experiment_id: str,
    observation: dict,
    model: str,
    configuration: str,
    error: Exception,
    fingerprint: str | None = None,
) -> dict:
    return {
        "result_id": uuid.uuid4().hex,
        "experiment_id": experiment_id,
        "observation_id": observation["observation_id"],
        "category": observation["category"],
        "task": observation["task"],
        "domain": observation["domain"],
        "original_index": observation["original_index"],
        "perception_category": observation.get("perception_category"),
        "model_requested": model,
        "configuration": configuration,
        "inference_parameters": INFERENCE_PARAMETERS,
        "input_hash": fingerprint,
        "timestamp": utc_now(),
        "response_status": "api_failure",
        "error": str(error),
        "error_type": type(error).__name__,
        "reused": False,
        "raw_response": None,
    }


def _update_stats(stats: dict, result: dict) -> None:
    stats["completed"] += 1
    status = result["response_status"]
    if status == "correct":
        stats["correct"] += 1
    elif status == "incorrect":
        stats["incorrect"] += 1
    elif status == "invalid":
        stats["invalid"] += 1
    elif status in {"api_failure", "missing_input", "ambiguous"}:
        stats["failed"] += 1
    if result.get("reused"):
        stats["reused"] += 1
    elif status not in {"missing_input", "ambiguous", "in_flight"}:
        stats["inferred"] += 1
        if result.get("input_tokens"):
            stats["input_tokens"] += result["input_tokens"]
        if result.get("output_tokens"):
            stats["output_tokens"] += result["output_tokens"]
        cost = estimated_cost_for_record(result)
        if cost is not None:
            stats["estimated_cost_usd"] += cost


PROGRESS_REFRESH_SECONDS = 1.0


def _progress_payload(
    stats: dict,
    *,
    total: int,
    active: int,
    current_task: str | None,
    started: float,
    active_observation_ids: list[str] | None = None,
) -> dict:
    elapsed = time.perf_counter() - started
    remaining_obs = max(total - stats["completed"], 0)
    remaining = None
    throughput = None
    if stats["inferred"] > 0 and elapsed > 0:
        throughput = stats["inferred"] / elapsed
        remaining = remaining_obs / throughput if throughput else None
    observations_per_second = stats["completed"] / elapsed if elapsed > 0 else None
    return {
        **stats,
        "total": total,
        "active": active,
        "remaining": remaining_obs,
        "current_task": current_task,
        "active_observation_ids": list(active_observation_ids or []),
        "elapsed_seconds": elapsed,
        "remaining_seconds": remaining,
        "observations_per_second": observations_per_second,
        "inference_per_second": throughput,
    }


def run_experiment(
    experiment_dir: Path,
    selected: list[dict],
    *,
    client: object | None = None,
    enable_tracing: bool = True,
    charts_root: Path | None = None,
    experiments_root: Path | None = None,
    progress_callback=None,
    retry_ambiguous: bool = False,
    max_workers: int | None = None,
    global_lock: Path | None = None,
) -> dict:
    config = json.loads((experiment_dir / "config.json").read_text(encoding="utf-8"))
    if enable_tracing and not credentials_ready() and client is None:
        missing = ", ".join(missing_credential_names())
        raise RuntimeError(f"Missing environment variables: {missing}")

    workers = clamp_max_workers(max_workers or config.get("max_workers"))
    owns_global_lock = global_lock is None
    if owns_global_lock:
        global_lock = acquire_global_lock(experiments_root)
    result_index = None
    experiment_lock = None
    executor = None
    started = time.perf_counter()
    stats = {
        "correct": 0,
        "incorrect": 0,
        "invalid": 0,
        "failed": 0,
        "reused": 0,
        "inferred": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "estimated_cost_usd": 0.0,
        "completed": 0,
    }
    consecutive_failures = 0
    stop_submitting = False
    persistence_error = None
    interrupted = False
    futures: dict = {}
    pending = list(selected)
    seen_ids: set[str] = set()
    try:
        result_index = (
            load_result_index(experiments_root) if config.get("reuse_existing_results") else None
        )
        experiment_lock = acquire_experiment_lock(experiment_dir)
        update_experiment_status(experiment_dir, "running")
        total = len(selected)
        executor = ThreadPoolExecutor(max_workers=workers)

        def active_observation_ids() -> list[str]:
            return [observation["observation_id"] for observation, _ in futures.values()]

        def report_progress(current_task: str | None = None) -> None:
            if progress_callback is None:
                return
            active_ids = active_observation_ids()
            progress_callback(
                _progress_payload(
                    stats,
                    total=total,
                    active=len(futures),
                    current_task=current_task,
                    started=started,
                    active_observation_ids=active_ids,
                )
            )

        def persist_completed(result: dict, observation: dict) -> None:
            persist_result(experiment_dir, result)
            _update_stats(stats, result)
            report_progress(observation["task"])

        def collect_done(done_futures) -> None:
            nonlocal consecutive_failures, stop_submitting, persistence_error
            for future in done_futures:
                observation, fingerprint = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    result = _worker_failure_record(
                        config["experiment_id"],
                        observation,
                        config["model"],
                        config["configuration"],
                        exc,
                        fingerprint,
                    )
                try:
                    persist_completed(result, observation)
                except PersistenceError as exc:
                    persistence_error = exc
                    stop_submitting = True
                    try:
                        persist_result(experiment_dir, result)
                    except PersistenceError:
                        pass
                    continue
                status = result["response_status"]
                if status == "api_failure":
                    consecutive_failures += 1
                    if is_systemic_api_error(result.get("error_type"), result.get("error")):
                        stop_submitting = True
                    elif consecutive_failures >= 5:
                        stop_submitting = True
                else:
                    consecutive_failures = 0

        while pending or futures:
            while (
                pending
                and not stop_submitting
                and persistence_error is None
                and len(futures) < workers
            ):
                observation = pending.pop(0)
                observation_id = observation["observation_id"]
                if observation_id in seen_ids:
                    continue
                seen_ids.add(observation_id)
                fingerprint = observation_input_fingerprint(
                    observation,
                    model=config["model"],
                    configuration=config["configuration"],
                    charts_root=charts_root,
                )
                needs_api = _needs_api_request(
                    observation,
                    model=config["model"],
                    configuration=config["configuration"],
                    reuse_existing=config["reuse_existing_results"],
                    retry_ambiguous=retry_ambiguous,
                    experiments_root=experiments_root,
                    charts_root=charts_root,
                    fingerprint=fingerprint,
                    result_index=result_index,
                    current_experiment_id=config["experiment_id"],
                )
                if not needs_api or fingerprint is None:
                    result = execute_observation(
                        experiment_id=config["experiment_id"],
                        observation=observation,
                        model=config["model"],
                        configuration=config["configuration"],
                        reuse_existing=config["reuse_existing_results"],
                        experiments_root=experiments_root,
                        charts_root=charts_root,
                        client=client,
                        enable_tracing=enable_tracing,
                        retry_ambiguous=retry_ambiguous,
                        result_index=result_index,
                    )
                    persist_completed(result, observation)
                    continue
                try:
                    persist_result(
                        experiment_dir,
                        _in_flight_record(
                            config["experiment_id"],
                            observation,
                            config["model"],
                            config["configuration"],
                            fingerprint,
                        ),
                    )
                except PersistenceError as exc:
                    persistence_error = exc
                    stop_submitting = True
                    pending.insert(0, observation)
                    seen_ids.remove(observation_id)
                    break
                future = executor.submit(
                    execute_observation,
                    experiment_id=config["experiment_id"],
                    observation=observation,
                    model=config["model"],
                    configuration=config["configuration"],
                    reuse_existing=config["reuse_existing_results"],
                    experiments_root=experiments_root,
                    charts_root=charts_root,
                    client=client,
                    enable_tracing=enable_tracing,
                    retry_ambiguous=retry_ambiguous,
                    result_index=result_index,
                )
                futures[future] = (observation, fingerprint)
                report_progress(observation["task"])
            if not futures:
                break
            done, _ = wait(
                tuple(futures),
                timeout=PROGRESS_REFRESH_SECONDS,
                return_when=FIRST_COMPLETED,
            )
            if done:
                collect_done(done)
            else:
                report_progress()
        if persistence_error is not None:
            update_experiment_status(experiment_dir, "stopped")
            raise persistence_error
        done_ids = completed_observation_ids(experiment_dir)
        selected_ids = set(config.get("selected_observation_ids") or [])
        status = "completed" if selected_ids <= done_ids and not stop_submitting else "stopped"
        update_experiment_status(experiment_dir, status)
        loaded = load_experiment(experiment_dir)
        return loaded or {"config": config, "records": []}
    except BaseException:
        interrupted = True
        stop_submitting = True
        if futures:
            done, not_done = wait(tuple(futures), timeout=None)
            for future in done:
                observation, fingerprint = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    result = _worker_failure_record(
                        config["experiment_id"],
                        observation,
                        config["model"],
                        config["configuration"],
                        exc,
                        fingerprint,
                    )
                try:
                    persist_result(experiment_dir, result)
                except PersistenceError:
                    pass
            for future in not_done:
                future.cancel()
        try:
            update_experiment_status(experiment_dir, "stopped")
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=interrupted)
        if enable_tracing:
            flush_tracing()
        if experiment_lock is not None:
            release_lock(experiment_lock)
        if owns_global_lock and global_lock is not None:
            release_lock(global_lock)


def observation_from_selection(task: str, index: int, dataset_root: Path | None = None) -> dict:
    records = load_task(task, dataset_root)
    record = records[index]
    return {
        "observation_id": observation_id(task, index),
        "category": TASK_BY_NAME[task]["category"],
        "task": task,
        "domain": observation_domain(record),
        "original_index": index,
        "perception_category": record.get("category") if task == "perception" else None,
        "record": record,
    }


def classify_result_for_observation(
    *,
    task: str,
    index: int,
    model: str,
    configuration: str,
    dataset_root: Path | None = None,
    charts_root: Path | None = None,
    experiments_root: Path | None = None,
) -> dict:
    observation = observation_from_selection(task, index, dataset_root)
    image_jpeg = load_observation_chart(task, index, charts_root)
    prepared = prepare_configuration_input(observation["record"], task, configuration, image_jpeg)
    fingerprint = input_fingerprint(
        model=model,
        configuration=configuration,
        task=task,
        observation_index=index,
        prompt=prepared["prompt"],
        image_jpeg=image_jpeg if configuration_needs_image(configuration) else None,
    )
    return classify_observation_reuse(
        fingerprint=fingerprint,
        observation_id=observation["observation_id"],
        experiments_root=experiments_root,
        result_index=load_result_index(experiments_root),
    )


def find_compatible_result_for_observation(
    *,
    task: str,
    index: int,
    model: str,
    configuration: str,
    dataset_root: Path | None = None,
    charts_root: Path | None = None,
    experiments_root: Path | None = None,
) -> dict | None:
    classification = classify_result_for_observation(
        task=task,
        index=index,
        model=model,
        configuration=configuration,
        dataset_root=dataset_root,
        charts_root=charts_root,
        experiments_root=experiments_root,
    )
    if classification["kind"] != "reusable":
        return None
    return classification["record"]
