"""TSRBench loading and numerical, visual, and multimodal input preparation.

This file adapts TSRBench input preparation, chart rendering, numerical
serialization, choice formatting, and prompt wording. The adapted files were
modified for complete numerical sequences, persisted JPEG reuse, and local
dataset schemas.

Upstream sources:
https://github.com/tianyi-lab/TSRBench
inference/text_gpt/text_inference.py
inference/text_gpt/text_inference_abductive.py
inference/vision_gpt/vision_inference.py
inference/vision_gpt/vision_inference_abductive.py
inference/multimodal_gpt/evaluate_gpt_multimodal.py
inference/multimodal_gpt/evaluate_gpt_abductive_multimodal.py

TSRBench is licensed under the Apache License 2.0. A copy of that license is
included at third_party/TSRBench/LICENSE. This notice does not license the
rest of this project.
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "tsrbench"
CHARTS_ROOT = PROJECT_ROOT / "data" / "charts"
JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
CHOICE_LABELS = ["A", "B", "C", "D", "E", "F", "G"]
PRIVILEGED_FIELDS = (
    "answer",
    "ground_truth_value",
    "condition",
    "original_question",
    "critical_moment",
)

TASKS = (
    {
        "category": "Perception",
        "task": "perception",
        "relative_path": "perception/perception.jsonl",
    },
    {
        "category": "Reasoning",
        "task": "causal_reasoning",
        "relative_path": "reasoning/causal_reasoning.jsonl",
    },
    {
        "category": "Reasoning",
        "task": "inductive_reasoning",
        "relative_path": "reasoning/inductive_reasoning.jsonl",
    },
    {
        "category": "Reasoning",
        "task": "numerical_reasoning",
        "relative_path": "reasoning/numerical_reasoning.jsonl",
    },
    {
        "category": "Reasoning",
        "task": "temporal_relation_reasoning",
        "relative_path": "reasoning/temporal_relation_reasoning.jsonl",
    },
    {
        "category": "Reasoning",
        "task": "etiological_reasoning",
        "relative_path": "reasoning/etiological_reasoning.jsonl",
    },
    {
        "category": "Reasoning",
        "task": "abductive_reasoning",
        "relative_path": "reasoning/abductive_reasoning.jsonl",
    },
    {
        "category": "Reasoning",
        "task": "deductive_reasoning",
        "relative_path": "reasoning/deductive_reasoning.jsonl",
    },
    {
        "category": "Prediction",
        "task": "time_series_forecasting",
        "relative_path": "prediction/time_series_forecasting.jsonl",
    },
    {
        "category": "Prediction",
        "task": "event_prediction",
        "relative_path": "prediction/event_prediction.jsonl",
    },
    {
        "category": "Decision",
        "task": "qualitative_decision",
        "relative_path": "decision/qualitative_decision.jsonl",
    },
    {
        "category": "Decision",
        "task": "quantitative_decision",
        "relative_path": "decision/quantitative_decision.jsonl",
    },
)
TASK_BY_NAME = {item["task"]: item for item in TASKS}
CATEGORIES = ("Perception", "Reasoning", "Prediction", "Decision")


def task_path(task: str, dataset_root: Path | None = None) -> Path:
    root = Path(dataset_root) if dataset_root is not None else DATASET_ROOT
    return root / TASK_BY_NAME[task]["relative_path"]


def missing_task_files(dataset_root: Path | None = None) -> list[str]:
    root = Path(dataset_root) if dataset_root is not None else DATASET_ROOT
    return [item["task"] for item in TASKS if not (root / item["relative_path"]).exists()]


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file in original order.

    Empty lines are ignored. Malformed JSON raises ValueError.
    """
    dataset_path = Path(path)
    records: list[dict] = []
    with dataset_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in {dataset_path} on line {line_number}: {exc}"
                ) from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected a JSON object in {dataset_path} on line {line_number}")
            records.append(item)
    return records


def load_task(task: str, dataset_root: Path | None = None) -> list[dict]:
    """Load one TSRBench task file in original order."""
    return load_jsonl(task_path(task, dataset_root))


def format_timeseries_as_text(timeseries: list, series_names: list | None = None) -> str:
    """Serialize complete numerical sequences using the original TSRBench formatting."""
    text_parts = []
    for i, ts in enumerate(timeseries):
        if series_names and i < len(series_names):
            name = series_names[i]
        else:
            name = f"Series {i + 1}"

        if isinstance(ts[0], float):
            values_str = ", ".join([f"{v:.2f}" for v in ts])
        else:
            values_str = ", ".join([f"{v}" for v in ts])

        text_parts.append(f"{name}: [{values_str}]")
    return "\n".join(text_parts)


def format_choices(choices: list | dict) -> str:
    """Format answer options with the original TSRBench labels and ordering."""
    if isinstance(choices, dict):
        choice_text = "\n"
        for key in sorted(choices.keys()):
            choice_text += f"{key}. {choices[key]}\n"
        return choice_text
    return "".join(f"{CHOICE_LABELS[i]}. {val}\n" for i, val in enumerate(choices))


def extract_perception_choices(question: str) -> list[str]:
    """Read embedded perception options from the original question text."""
    choices = []
    for line in question.splitlines():
        match = re.match(r"^([A-G])\.\s+(.*)$", line.strip())
        if match:
            choices.append(match.group(2))
    return choices


def observation_question(record: dict, task: str) -> str:
    if task == "abductive_reasoning":
        return record["multiple_choice_question"]["question"]
    return record["question"]


def observation_choices(record: dict, task: str) -> list | dict | None:
    if task == "abductive_reasoning":
        return record["multiple_choice_question"]["choices"]
    if task == "perception":
        extracted = extract_perception_choices(record["question"])
        return extracted or None
    return record.get("choices")


def observation_domain(record: dict) -> str | None:
    domain = record.get("domain")
    if isinstance(domain, str) and domain:
        return domain
    return None


def observation_series(record: dict, task: str) -> tuple[list, list | None]:
    """Return complete original series and names for explorer display."""
    if task == "abductive_reasoning":
        series = record["numerical_time_series"]
        timeseries = [
            series["wp_Team A"]["history"] + series["wp_Team A"]["future"],
            series["wp_Team B"]["history"] + series["wp_Team B"]["future"],
            series["Team A_Score"]["history"] + series["Team A_Score"]["future"],
            series["Team B_Score"]["history"] + series["Team B_Score"]["future"],
        ]
        names = [
            "wp_Team A",
            "wp_Team B",
            "Team A_Score",
            "Team B_Score",
        ]
        return timeseries, names
    return record["timeseries"], record.get("name_of_series")


def format_observation_series_text(record: dict, task: str) -> str:
    timeseries, series_names = observation_series(record, task)
    if task == "abductive_reasoning":
        lines = []
        for name, series in zip(series_names, timeseries, strict=True):
            if name.startswith("wp_"):
                values = ", ".join(f"{value:.3f}" for value in series)
            else:
                values = ", ".join(str(value) for value in series)
            lines.append(f"{name}: [{values}]")
        return "\n".join(lines)
    return format_timeseries_as_text(timeseries, series_names)


def ground_truth_payload(record: dict, task: str) -> dict:
    """Collect privileged answer fields for explorer display only."""
    payload: dict = {}
    if task == "abductive_reasoning":
        payload["answer"] = record["multiple_choice_question"]["answer"]
        if "critical_moment" in record:
            payload["critical_moment"] = record["critical_moment"]
        return payload
    if "answer" in record:
        payload["answer"] = record["answer"]
    if "ground_truth_value" in record:
        payload["ground_truth_value"] = record["ground_truth_value"]
    if "condition" in record:
        payload["condition"] = record["condition"]
    if "original_question" in record:
        payload["original_question"] = record["original_question"]
    return payload


def filter_series_for_chart(
    timeseries: list, series_names: list | None, task_type: str | None
) -> tuple[list, list[str]]:
    """Apply the original TSRBench chart series filters."""
    n_series = len(timeseries)
    if series_names is None:
        names = [f"series_{i}" for i in range(n_series)]
    else:
        names = list(series_names)

    task = (task_type or "").lower()
    filtered_ts = []
    filtered_names = []
    for i, ts in enumerate(timeseries):
        name = names[i] if i < len(names) else ""
        name_lower = name.strip().lower() if isinstance(name, str) else ""
        if "temporal" in task and name_lower == "time stamps":
            continue
        if "etiological" in task and name_lower == "time":
            continue
        filtered_ts.append(ts)
        filtered_names.append(name)

    if not filtered_ts:
        return list(timeseries), names
    return filtered_ts, filtered_names


def generate_chart_jpeg(
    timeseries: list, series_names: list | None = None, task_type: str | None = None
) -> bytes:
    """Render the original TSRBench chart as JPEG bytes."""
    filtered_ts, filtered_names = filter_series_for_chart(timeseries, series_names, task_type)
    n_series = len(filtered_ts)

    if n_series == 1:
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.plot(filtered_ts[0], linewidth=2, color="blue")
        ax.grid(True)
        if filtered_names:
            ax.set_title(filtered_names[0], fontsize=10, fontweight="bold")
        ax.set_xlabel("Time / Index")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        fig, axes = plt.subplots(n_series, 1, figsize=(6, n_series * 1.3))
        axes = list(axes)
        for i in range(n_series):
            axes[i].plot(filtered_ts[i])
            axes[i].grid(True, alpha=0.3)
            if filtered_names and i < len(filtered_names):
                axes[i].set_ylabel(filtered_names[i], fontsize=9, fontweight="bold")
            axes[i].set_xlabel("Time / Index")
            axes[i].spines["top"].set_visible(False)
            axes[i].spines["right"].set_visible(False)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="JPEG", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def chart_path(
    category: str,
    task: str,
    index: int,
    charts_root: Path | None = None,
) -> Path:
    """Return the persisted JPEG path for one original observation index."""
    root = Path(charts_root) if charts_root is not None else CHARTS_ROOT
    return root / category.lower() / task / f"{index:04d}.jpg"


def chart_path_for_task(
    task: str,
    index: int,
    charts_root: Path | None = None,
) -> Path:
    return chart_path(TASK_BY_NAME[task]["category"], task, index, charts_root)


def is_valid_jpeg(data: bytes) -> bool:
    return len(data) >= 4 and data.startswith(JPEG_SOI) and data.endswith(JPEG_EOI)


def is_valid_chart_file(path: Path) -> bool:
    chart_file = Path(path)
    if not chart_file.is_file():
        return False
    try:
        return is_valid_jpeg(chart_file.read_bytes())
    except OSError:
        return False


def save_chart_jpeg(path: Path, image_jpeg: bytes) -> None:
    """Write JPEG bytes without re-encoding."""
    if not is_valid_jpeg(image_jpeg):
        raise ValueError(f"Refusing to save invalid JPEG bytes to {path}")
    chart_file = Path(path)
    chart_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = chart_file.with_suffix(".jpg.tmp")
    temporary_path.write_bytes(image_jpeg)
    temporary_path.replace(chart_file)


def load_chart_jpeg(path: Path) -> bytes | None:
    """Load persisted JPEG bytes. Return None when the chart is missing or invalid."""
    chart_file = Path(path)
    if not chart_file.is_file():
        return None
    try:
        image_jpeg = chart_file.read_bytes()
    except OSError:
        return None
    if not is_valid_jpeg(image_jpeg):
        return None
    return image_jpeg


def missing_chart_message(path: Path) -> str:
    return (
        f"Chart not found or invalid: `{path}`. "
        "Generate charts with `uv run python generate_charts.py`."
    )


def generate_observation_chart(record: dict, task: str) -> bytes:
    """Render the original TSRBench chart for one observation."""
    if task == "abductive_reasoning":
        return generate_abductive_chart_jpeg(record)
    return generate_chart_jpeg(record["timeseries"], record.get("name_of_series"), task)


def generate_abductive_chart_jpeg(record: dict) -> bytes:
    """Render the original abductive win-probability chart as JPEG bytes."""
    ts_data = record["numerical_time_series"]
    team_a_wp_hist = ts_data["wp_Team A"]["history"]
    team_a_wp_fut = ts_data["wp_Team A"]["future"]
    team_b_wp_hist = ts_data["wp_Team B"]["history"]
    team_b_wp_fut = ts_data["wp_Team B"]["future"]
    team_a_wp = team_a_wp_hist + team_a_wp_fut
    critical_idx = len(team_a_wp_hist)
    total_points = len(team_a_wp)

    fig, ax = plt.subplots(figsize=(12, 6))
    x_axis = list(range(total_points))
    ax.plot(
        x_axis[:critical_idx],
        team_a_wp_hist,
        "b-",
        linewidth=2,
        label="Team A Win Prob (History)",
        alpha=0.8,
    )
    ax.plot(
        x_axis[critical_idx:],
        team_a_wp_fut,
        "b--",
        linewidth=2,
        label="Team A Win Prob (Future)",
        alpha=0.8,
    )
    ax.plot(
        x_axis[:critical_idx],
        team_b_wp_hist,
        "r-",
        linewidth=2,
        label="Team B Win Prob (History)",
        alpha=0.8,
    )
    ax.plot(
        x_axis[critical_idx:],
        team_b_wp_fut,
        "r--",
        linewidth=2,
        label="Team B Win Prob (Future)",
        alpha=0.8,
    )
    ax.axvline(
        x=critical_idx,
        color="green",
        linestyle="--",
        linewidth=2,
        alpha=0.7,
        label="Critical Moment",
    )
    ax.set_xlim(0, total_points)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Event Index", fontsize=11)
    ax.set_ylabel("Win Probability", fontsize=11)
    ax.set_title("Win Probability Evolution", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="JPEG", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def build_multimodal_prompt(question: str, text_representation: str, choice_text: str) -> str:
    """Construct the original TSRBench multimodal text prompt."""
    return f"""You are provided with time series data in BOTH text format and visual format (image).

**Text Representation:**
{text_representation}

**Question:**
{question}

**Options:**
{choice_text}

Analyze the time series using both the numerical data and the visualization. """


def build_messages(prompt: str, image_jpeg: bytes) -> list[dict]:
    image_b64 = base64.b64encode(image_jpeg).decode("utf-8")
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
            ],
        }
    ]


def review_notes_for_record(record: dict, task: str | None) -> list[str]:
    notes: list[str] = []
    if task == "perception":
        notes.append(
            "Perception questions contain <ts><ts/> placeholders and embedded choices. "
            "Numerical preparation fills those placeholders with complete numerical sequences. "
            "Visual and multimodal preparation leave the placeholders unchanged and read "
            "choices from a missing choices field."
        )
    if task not in {"perception", "abductive_reasoning"} and not record.get("name_of_series"):
        notes.append(
            "The original text script requires name_of_series. Missing names use "
            "the Series N fallback so every numerical sequence remains in the numerical prompt."
        )
    if task == "time_series_forecasting":
        names = record.get("name_of_series") or []
        if len(names) != len(record["timeseries"]):
            notes.append(
                "Forecasting records provide one series name for four OHLC-like "
                "channels. Numerical and multimodal preparation keep every channel and "
                "fall back to Series 2, Series 3, and Series 4. Visual preparation lists "
                "only the original series names."
            )
    if task == "abductive_reasoning":
        notes.append(
            "The numerical representation preserves the post-critical probability "
            "sample and correctly aligns future event timestamps."
        )
    if task == "causal_reasoning":
        notes.append(
            "Causal choices are adjacency matrices. The original formatter inserts "
            "the Python string representation of each matrix into the prompt."
        )
    if task == "deductive_reasoning":
        notes.append(
            "Deductive choices repeat the candidate series already present in timeseries. "
            "The original formatter inserts those full sequences into the options block."
        )
    return notes


def _attach_chart(
    prepared: dict,
    image_jpeg: bytes | None,
    encode_image: bool = True,
) -> dict:
    prepared["image_jpeg"] = image_jpeg
    if image_jpeg is None:
        prepared["messages"] = None
    elif encode_image:
        prepared["messages"] = build_messages(prepared["prompt"], image_jpeg)
    else:
        prepared["messages"] = None
    return prepared


def prepare_abductive_multimodal_input(
    record: dict,
    image_jpeg: bytes | None = None,
    generate_chart: bool = True,
    encode_image: bool = True,
) -> dict:
    """Prepare the original abductive multimodal prompt and chart."""
    history_events = record["context"]["history_events"]
    history_times = record["context"]["history_times"]
    future_events = record["context"]["future_events"]
    future_times = record["context"]["future_times"]
    mcq = record["multiple_choice_question"]
    question = mcq["question"]
    choices = mcq["choices"]
    past_events_text = "Past Events (History):\n"
    for time, event in zip(history_times, history_events, strict=True):
        past_events_text += f"- {time}: {event}\n"

    future_events_text = "Future Events:\n"
    for time, event in zip(future_times, future_events, strict=True):
        future_events_text += f"- {time}: {event}\n"

    timeseries_text = format_abductive_win_probability_table(record)

    labels = ["A", "B", "C", "D", "E", "F"]
    choice_text = "\nOptions:\n"
    for i, choice in enumerate(choices):
        choice_text += f"{labels[i]}. {choice}\n"

    prompt = (
        "You are an expert in basketball game analysis. "
        "Your task is to perform abductive reasoning.\n"
        "Given a sequence of past events, future events, and corresponding time series "
        "data from a game, determine the most plausible event that occurred in between "
        "to link them.\n\n"
        "--- CONTEXT ---\n"
        f"{past_events_text.strip()}\n"
        "\n... [A CRITICAL EVENT HAPPENED HERE] ...\n\n"
        f"{future_events_text.strip()}\n\n"
        f"{timeseries_text.strip()}\n\n"
        "The accompanying image also shows the win probability time series for both teams. "
        "The solid lines represent history, dashed lines represent future, and the "
        "vertical green line marks the critical moment.\n\n"
        "--- TASK ---\n"
        f"{question}\n"
        f"{choice_text.strip()}\n\n"
        "Based on the context, events, time series data (both in text and visual format), "
        "what is the most likely event that happened? "
        "Please only respond with a JSON object containing your answer without any other "
        'explanations: {"answer": "X"}.'
    )

    if image_jpeg is None and generate_chart:
        image_jpeg = generate_abductive_chart_jpeg(record)
    notes = review_notes_for_record(record, "abductive_reasoning")
    display_ts, display_names = observation_series(record, "abductive_reasoning")
    return _attach_chart(
        {
            "review_required": bool(notes),
            "review_notes": notes,
            "prompt": prompt,
            "text_representation": format_observation_series_text(record, "abductive_reasoning"),
            "choice_text": choice_text,
            "series_count": len(display_ts),
            "series_lengths": [len(series) for series in display_ts],
            "series_names": display_names,
        },
        image_jpeg,
        encode_image=encode_image,
    )


def prepare_multimodal_input(
    record: dict,
    task: str | None = None,
    image_jpeg: bytes | None = None,
    generate_chart: bool = True,
    encode_image: bool = True,
) -> dict:
    """Prepare the multimodal text and image that would be sent to the model.

    Ground-truth fields are not read. When image_jpeg is provided, those exact
    bytes are used. Chart generation is skipped when generate_chart is False.
    """
    if task == "abductive_reasoning" or (task is None and "multiple_choice_question" in record):
        return prepare_abductive_multimodal_input(
            record,
            image_jpeg=image_jpeg,
            generate_chart=generate_chart,
            encode_image=encode_image,
        )

    timeseries = record["timeseries"]
    series_names = record.get("name_of_series")
    question = record["question"]
    choices = record.get("choices", [])

    text_representation = format_timeseries_as_text(timeseries, series_names)
    choice_text = format_choices(choices)
    prompt = build_multimodal_prompt(question, text_representation, choice_text)
    if image_jpeg is None and generate_chart:
        image_jpeg = generate_chart_jpeg(timeseries, series_names, task)
    notes = review_notes_for_record(record, task)
    return _attach_chart(
        {
            "review_required": bool(notes),
            "review_notes": notes,
            "prompt": prompt,
            "text_representation": text_representation,
            "choice_text": choice_text,
            "series_count": len(timeseries),
            "series_lengths": [len(series) for series in timeseries],
            "series_names": series_names,
        },
        image_jpeg,
        encode_image=encode_image,
    )


def prepare_persisted_multimodal_input(
    record: dict,
    task: str,
    index: int,
    charts_root: Path | None = None,
) -> dict:
    """Prepare multimodal input from a previously generated chart.

    Ground-truth fields are not read. Missing or invalid charts raise FileNotFoundError.
    """
    path = chart_path_for_task(task, index, charts_root)
    image_jpeg = load_chart_jpeg(path)
    if image_jpeg is None:
        raise FileNotFoundError(missing_chart_message(path))
    return prepare_multimodal_input(record, task, image_jpeg=image_jpeg, generate_chart=False)


def public_record(record: dict) -> dict:
    """Return a copy of the observation without privileged answer fields."""
    public = {key: value for key, value in record.items() if key not in PRIVILEGED_FIELDS}
    mcq = public.get("multiple_choice_question")
    if isinstance(mcq, dict):
        public["multiple_choice_question"] = {
            key: value for key, value in mcq.items() if key != "answer"
        }
    return public


def format_text_series_values(series: list, use_float: bool) -> str:
    """Serialize one complete series with the original text-only precision."""
    if use_float:
        return ",".join(f"{value:.2f}" for value in series)
    return ",".join(f"{value}" for value in series)


def fill_text_placeholders(question: str, timeseries: list) -> str:
    """Insert complete numerical sequences into original <ts><ts/> placeholders."""
    prompt_list = question.split("<ts><ts/>")
    prompt = prompt_list[0]
    use_float = isinstance(timeseries[0][0], float)
    for index, series in enumerate(timeseries):
        prompt += format_text_series_values(series, use_float) + prompt_list[index + 1]
    return prompt


def text_series_names(record: dict) -> list[str]:
    """Return original series names, filling missing names with Series N."""
    names = record.get("name_of_series") or []
    return [
        names[index] if index < len(names) else f"Series {index + 1}"
        for index in range(len(record["timeseries"]))
    ]


def build_text_messages(prompt: str, content_as_text_part: bool = True) -> list[dict]:
    if content_as_text_part:
        content: str | list[dict] = [{"type": "text", "text": prompt}]
    else:
        content = prompt
    return [{"role": "user", "content": content}]


def format_abductive_events(record: dict) -> tuple[str, str]:
    history_events = record["context"]["history_events"]
    history_times = record["context"]["history_times"]
    future_events = record["context"]["future_events"]
    future_times = record["context"]["future_times"]
    past_events_text = "Past Events (History):\n"
    for time, event in zip(history_times, history_events, strict=True):
        past_events_text += f"- {time}: {event}\n"
    future_events_text = "Future Events:\n"
    for time, event in zip(future_times, future_events, strict=True):
        future_events_text += f"- {time}: {event}\n"
    return past_events_text, future_events_text


def format_abductive_choices(choices: list) -> str:
    labels = ["A", "B", "C", "D", "E", "F"]
    choice_text = "\nOptions:\n"
    for index, choice in enumerate(choices):
        choice_text += f"{labels[index]}. {choice}\n"
    return choice_text


AFTER_CRITICAL_EVENT_LABEL = "After critical event"


def abductive_observation_identity(record: dict) -> str:
    filename = record.get("game_filename")
    if isinstance(filename, str) and filename:
        return filename
    return "unknown observation"


def format_abductive_win_probability_table(record: dict) -> str:
    """Build the abductive win-probability table with the post-critical sample."""
    identity = abductive_observation_identity(record)
    try:
        history_times = record["context"]["history_times"]
        future_times = record["context"]["future_times"]
        team_a = record["numerical_time_series"]["wp_Team A"]
        team_b = record["numerical_time_series"]["wp_Team B"]
        team_a_history = team_a["history"]
        team_a_future = team_a["future"]
        team_b_history = team_b["history"]
        team_b_future = team_b["future"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unexpected abductive schema for {identity}: {exc}") from exc

    if (
        len(history_times) != len(team_a_history)
        or len(history_times) != len(team_b_history)
        or len(team_a_future) != len(future_times) + 1
        or len(team_b_future) != len(future_times) + 1
    ):
        raise ValueError(
            "Unexpected abductive sequence lengths for "
            f"{identity}: history_times={len(history_times)}, "
            f"team_a_history={len(team_a_history)}, team_b_history={len(team_b_history)}, "
            f"future_times={len(future_times)}, team_a_future={len(team_a_future)}, "
            f"team_b_future={len(team_b_future)}."
        )

    timeseries_text = "\nTime Series Data (Win Probability):\n"
    timeseries_text += "Time | Team A Win Prob | Team B Win Prob\n"
    timeseries_text += "-" * 60 + "\n"
    for index, time in enumerate(history_times):
        timeseries_text += f"{time} | {team_a_history[index]:.3f} | {team_b_history[index]:.3f}\n"
    timeseries_text += (
        f"{AFTER_CRITICAL_EVENT_LABEL} | {team_a_future[0]:.3f} | {team_b_future[0]:.3f}\n"
    )
    for index, time in enumerate(future_times):
        timeseries_text += (
            f"{time} | {team_a_future[index + 1]:.3f} | {team_b_future[index + 1]:.3f}\n"
        )
    return timeseries_text


def prepare_abductive_numerical_input(record: dict) -> dict:
    """Prepare the original abductive text-only prompt."""
    question = record["multiple_choice_question"]["question"]
    choices = record["multiple_choice_question"]["choices"]
    past_events_text, future_events_text = format_abductive_events(record)
    timeseries_text = format_abductive_win_probability_table(record)
    choice_text = format_abductive_choices(choices)
    prompt = (
        "Given a sequence of past events, future events, and corresponding time series "
        "data from a game, determine the most plausible event that occurred in between "
        "to link them.\n\n"
        "--- CONTEXT ---\n"
        f"{past_events_text.strip()}\n"
        "\n... [A CRITICAL EVENT HAPPENED HERE] ...\n\n"
        f"{future_events_text.strip()}\n\n"
        f"{timeseries_text.strip()}\n\n"
        "--- TASK ---\n"
        f"{question}\n"
        f"{choice_text.strip()}\n\n"
        "Based on the context, events, and time series data, what is the most likely "
        "event that happened? Please respond with a JSON object containing your answer: "
        '{"answer": "X"}.'
    )
    return {
        "prompt": prompt,
        "messages": build_text_messages(prompt, content_as_text_part=False),
        "image_jpeg": None,
        "choice_text": choice_text,
        "review_notes": review_notes_for_record(record, "abductive_reasoning"),
    }


def prepare_numerical_input(record: dict, task: str) -> dict:
    """Prepare the original TSRBench text-only prompt with complete sequences.

    Ground-truth fields are not read. The original [::4] and [::6] subsampling
    is disabled so every numerical observation is preserved.
    """
    if task == "abductive_reasoning":
        return prepare_abductive_numerical_input(record)

    question = record["question"]
    timeseries = record["timeseries"]
    if "<ts><ts/>" in question:
        prompt = fill_text_placeholders(question, timeseries)
        choice_text = ""
    else:
        choices = record.get("choices", [])
        choice_text = format_choices(choices)
        question_text = question + " Here are the time series"
        for name in text_series_names(record):
            question_text += f" '{name}': <ts><ts/>. "
        question_text += (
            " Select from the options below:"
            + choice_text
            + "Output your reasoning and answer in JSON format."
        )
        prompt = fill_text_placeholders(question_text, timeseries)
    return {
        "prompt": prompt,
        "messages": build_text_messages(prompt),
        "image_jpeg": None,
        "choice_text": choice_text,
        "review_notes": review_notes_for_record(record, task),
    }


def prepare_abductive_visual_input(
    record: dict,
    image_jpeg: bytes | None,
    encode_image: bool = True,
) -> dict:
    """Prepare the original abductive visual-only prompt and chart."""
    question = record["multiple_choice_question"]["question"]
    choices = record["multiple_choice_question"]["choices"]
    past_events_text, future_events_text = format_abductive_events(record)
    choice_text = format_abductive_choices(choices)
    # Preserve the original vision_inference_abductive.py prompt, including indentation.
    prompt = (
        "You are an expert in basketball game analysis. Your task is to perform abductive reasoning.\n"  # noqa: E501
        "    Given a sequence of past events, future events, and corresponding time series data from a game, determine the most plausible event that occurred in between to link them.\n"  # noqa: E501
        "\n"
        "    --- CONTEXT ---\n"
        f"    {past_events_text.strip()}\n"
        "    ... [A CRITICAL EVENT HAPPENED HERE] ...\n"
        f"    {future_events_text.strip()}\n"
        "    The image shows the win probability time series for both teams over the course of events. The vertical line marks the critical moment.\n"  # noqa: E501
        "    --- TASK ---\n"
        f"    {question}\n"
        f"    {choice_text.strip()}\n"
        "\n"
        "    Based on the context, events, and time series data in the image, what is the most likely event that happened? Please respond with a JSON object containing and answer: "  # noqa: E501
        '{"answer": "X"}.'
    )
    prepared = {
        "prompt": prompt,
        "choice_text": choice_text,
        "review_notes": review_notes_for_record(record, "abductive_reasoning"),
    }
    return _attach_chart(prepared, image_jpeg, encode_image=encode_image)


def prepare_visual_input(
    record: dict,
    task: str,
    image_jpeg: bytes | None = None,
    generate_chart: bool = True,
    encode_image: bool = True,
) -> dict:
    """Prepare the original TSRBench visual-only prompt and chart.

    Ground-truth fields are not read. When image_jpeg is provided, those exact
    bytes are used. Chart generation is skipped when generate_chart is False.
    """
    if image_jpeg is None and generate_chart:
        image_jpeg = generate_observation_chart(record, task)
    if task == "abductive_reasoning":
        return prepare_abductive_visual_input(record, image_jpeg, encode_image=encode_image)

    question = record["question"]
    choices = record.get("choices", [])
    series_names = record.get("name_of_series")
    choice_text = format_choices(choices)
    if series_names:
        question = (
            "The time series in the image correspond to: "
            + ", ".join(series_names)
            + ".\n\n"
            + question
        )
    prompt = (
        question
        + "\n\nSelect from the options below:"
        + choice_text
        + "\nOutput your reasoning and answer in JSON format."
    )
    prepared = {
        "prompt": prompt,
        "choice_text": choice_text,
        "review_notes": review_notes_for_record(record, task),
    }
    return _attach_chart(prepared, image_jpeg, encode_image=encode_image)
