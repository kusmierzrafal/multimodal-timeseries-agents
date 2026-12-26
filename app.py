import json

import streamlit as st

from experiments import (
    ExperimentLockError,
    classify_result_for_observation,
    find_compatible_result_for_observation,
    launch_experiment,
    list_observations,
    observation_from_selection,
    plan_experiment,
    select_observations,
)
from inference import (
    CONFIGURATION_LABELS,
    CONFIGURATIONS,
    DEFAULT_CONFIGURATION,
    DEFAULT_MODEL,
    MODELS,
    credentials_ready,
    estimate_request_cost,
    estimated_cost_for_record,
    load_observation_chart,
    missing_credential_names,
    prepare_configuration_input,
)
from results import (
    COMPLEMENTARITY_PERCENT_KEYS,
    common_observation_ids,
    compatible_experiments,
    dataset_revision_compatible,
    detailed_benchmark_row,
    efficiency_row,
    evaluation_rules_compatible,
    experiment_summary_row,
    list_experiments,
    modality_complementarity,
    published_benchmark_rows,
    rows_to_csv,
)
from tsrbench import (
    CATEGORIES,
    TASKS,
    chart_path_for_task,
    format_choices,
    ground_truth_payload,
    load_chart_jpeg,
    load_task,
    missing_chart_message,
    missing_task_files,
    observation_choices,
    observation_domain,
    observation_question,
    observation_series,
    prepare_multimodal_input,
    prepare_numerical_input,
    prepare_visual_input,
)

EXPERIMENTAL_CONFIGURATIONS = [
    {
        "Configuration": "Numerical",
        "Input representation": "Numerical",
        "Model calls": 1,
    },
    {
        "Configuration": "Visual",
        "Input representation": "Visual",
        "Model calls": 1,
    },
    {
        "Configuration": "Multimodal",
        "Input representation": "Numerical and visual",
        "Model calls": 1,
    },
    {
        "Configuration": "Iterative Multimodal",
        "Input representation": "Numerical and visual",
        "Model calls": 3,
    },
    {
        "Configuration": "Multi-Agent",
        "Input representation": "Numerical and visual",
        "Model calls": 3,
    },
]
MODEL_LABELS = {model_id: label for model_id, label in MODELS.items()}
CONFIGURATION_OPTIONS = {CONFIGURATION_LABELS[name]: name for name in CONFIGURATIONS}


@st.cache_data
def cached_load_task(task: str) -> list[dict]:
    return load_task(task)


@st.cache_data
def cached_task_counts() -> dict[str, int]:
    return {item["task"]: len(load_task(item["task"])) for item in TASKS}


def format_accuracy(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.1%}"


def format_percent(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.1f}"


def format_usd(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"${value:.9f}"


def format_latency(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.2f} s"


def format_usd_range(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "unavailable"
    return f"{format_usd(low)} – {format_usd(high)}"


def render_cost_estimate(
    estimate: dict,
    *,
    selected: int,
    compatible: int,
    new_requests: int,
    remaining_low: float | None,
    remaining_high: float | None,
) -> None:
    st.write(f"Selected observations: {selected}")
    st.write(f"Compatible existing results: {compatible}")
    st.write(f"New requests: {new_requests}")
    if estimate.get("estimated_input_tokens") is None:
        st.write("Estimated input tokens: unavailable")
    else:
        st.write(f"Estimated input tokens: {estimate['estimated_input_tokens']}")
    st.write(
        "Estimated cost range: "
        + format_usd_range(
            estimate.get("estimated_cost_usd_low"),
            estimate.get("estimated_cost_usd_high"),
        )
    )
    st.write("Estimated remaining expenditure: " + format_usd_range(remaining_low, remaining_high))
    with st.expander("Cost estimation details"):
        for note in estimate.get("notes") or []:
            st.write(note)


def credential_notice() -> None:
    missing = missing_credential_names()
    if missing:
        st.info(
            "Real inference is disabled because these environment variables are missing: "
            + ", ".join(missing)
            + "."
        )


def render_overview() -> None:
    st.header("Research objective")
    st.write(
        "This thesis investigates whether cooperation between specialized numerical "
        "and visual large language model agents improves time series reasoning "
        "accuracy compared with single-agent approaches. The planned evaluation "
        "uses TSRBench as the primary dataset. All experimental configurations "
        "will use the same underlying vision-capable model."
    )

    st.header("Planned experimental configurations")
    st.write(
        "Numerical, Visual, and Multimodal baseline inference is implemented. "
        "Iterative Multimodal and Multi-Agent remain planned research configurations."
    )
    st.table(EXPERIMENTAL_CONFIGURATIONS)

    st.header("Implementation status")
    st.write(
        "Implemented: TSRBench dataset loading, persisted chart generation, "
        "Numerical, Visual, and Multimodal input preparation, Dataset Explorer, "
        "individual inference, experiment execution, and results inspection."
    )
    st.write(
        "Planned, not yet implemented: Iterative Multimodal and Multi-Agent "
        "inference, and agent communication inspection."
    )


def render_choice_text(choices: list | dict | None) -> None:
    if not choices:
        st.write("Answer choices are not stored in a separate field.")
        return
    st.text(format_choices(choices).rstrip())


def render_inference_result(result: dict) -> None:
    st.write(f"Predicted answer: {result.get('predicted_answer') or 'unavailable'}")
    st.write(f"Ground truth: {result.get('ground_truth')}")
    if result.get("response_status") == "correct":
        st.write("Correctness: correct")
    elif result.get("response_status") == "incorrect":
        st.write("Correctness: incorrect")
    else:
        st.write(f"Correctness: {result.get('response_status')}")
    if result.get("explanation"):
        st.write(f"Explanation: {result['explanation']}")
    st.write(f"Input tokens: {result.get('input_tokens')}")
    st.write(f"Output tokens: {result.get('output_tokens')}")
    original_cost = estimated_cost_for_record(result)
    if result.get("reused"):
        st.write("Result source: Reused")
        st.write(f"Original inference cost: {format_usd(original_cost)}")
        st.write("Additional inference cost: $0")
        st.write(f"Original inference latency: {format_latency(result.get('latency_seconds'))}")
        st.write(
            "Original Langfuse trace ID: " + (result.get("langfuse_trace_id") or "unavailable")
        )
    else:
        st.write("Result source: Newly generated")
        st.write(f"Latency: {format_latency(result.get('latency_seconds'))}")
        st.write(f"Estimated cost: {format_usd(original_cost)}")
        st.write(f"Langfuse trace ID: {result.get('langfuse_trace_id') or 'unavailable'}")
    if result.get("tracing_error"):
        st.warning(f"Langfuse tracing failed: {result['tracing_error']}")
    if result.get("error"):
        st.error(result["error"])
    with st.expander("Raw response"):
        st.text(result.get("raw_response") or "")


def render_individual_inference(task: str, index: int, record: dict) -> None:
    st.subheader("Individual inference")
    credential_notice()
    model_label = st.selectbox(
        "Model",
        list(MODEL_LABELS.values()),
        index=list(MODEL_LABELS.values()).index(MODEL_LABELS[DEFAULT_MODEL]),
        key="explorer_model",
    )
    configuration_label = st.selectbox(
        "Configuration",
        list(CONFIGURATION_OPTIONS),
        index=list(CONFIGURATION_OPTIONS).index(CONFIGURATION_LABELS[DEFAULT_CONFIGURATION]),
        key="explorer_configuration",
    )
    reuse_existing = st.checkbox("Reuse existing results", value=True, key="explorer_reuse")
    model = next(model_id for model_id, label in MODEL_LABELS.items() if label == model_label)
    configuration = CONFIGURATION_OPTIONS[configuration_label]
    image_jpeg = load_observation_chart(task, index)
    prepared = prepare_configuration_input(
        record, task, configuration, image_jpeg, encode_image=False
    )
    estimate = estimate_request_cost(
        model,
        prepared["prompt"],
        configuration in {"visual", "multimodal"},
        image_jpeg=image_jpeg if configuration in {"visual", "multimodal"} else None,
    )

    classification = {"kind": "new", "record": None}
    existing = None
    if reuse_existing:
        classification = classify_result_for_observation(
            task=task,
            index=index,
            model=model,
            configuration=configuration,
        )
        existing = find_compatible_result_for_observation(
            task=task,
            index=index,
            model=model,
            configuration=configuration,
        )
    retry_ambiguous = False
    if classification["kind"] == "ambiguous":
        st.warning(
            "A previous request for this observation has an ambiguous outcome or "
            "billing status. It will not be retried unless you confirm."
        )
        retry_ambiguous = st.checkbox(
            "I confirm retrying this ambiguous request.",
            key="explorer_retry_ambiguous",
        )
    will_execute = classification["kind"] in {"new", "retryable"} or (
        classification["kind"] == "ambiguous" and retry_ambiguous
    )
    remaining_low = estimate.get("estimated_cost_usd_low") if will_execute else 0.0
    remaining_high = estimate.get("estimated_cost_usd_high") if will_execute else 0.0
    render_cost_estimate(
        estimate,
        selected=1,
        compatible=1 if existing is not None else 0,
        new_requests=1 if will_execute else 0,
        remaining_low=remaining_low,
        remaining_high=remaining_high,
    )
    st.write(
        "Compatible existing result: yes"
        if existing is not None
        else "Compatible existing result: no"
    )
    if classification["kind"] == "retryable":
        st.write("Previous technical failure: safely retryable")
    if classification["kind"] == "ambiguous":
        st.write("Previous request: ambiguous, confirmation required before retry")

    result_key = f"{task}:{index}:{model}:{configuration}"
    if st.session_state.get("explorer_result_key") != result_key:
        st.session_state.pop("explorer_result", None)
        st.session_state["explorer_result_key"] = result_key

    run_disabled = (not credentials_ready() and will_execute) or (
        classification["kind"] == "ambiguous" and not retry_ambiguous
    )
    if st.button("Run inference", disabled=run_disabled, key="explorer_run"):
        observation = observation_from_selection(task, index)
        try:
            loaded = launch_experiment(
                model=model,
                configuration=configuration,
                reuse_existing=reuse_existing,
                selected=[observation],
                filters={
                    "category": observation["category"],
                    "task": task,
                    "domain": observation["domain"] or "All",
                    "observation_limit": 1,
                    "seed": 0,
                },
                max_workers=1,
                enable_tracing=credentials_ready(),
                retry_ambiguous=retry_ambiguous,
            )
        except ExperimentLockError:
            st.warning("Another experiment is already running. Wait for it to finish.")
        else:
            st.session_state["explorer_result"] = loaded["records"][-1]
            st.session_state["explorer_result_key"] = result_key

    if "explorer_result" in st.session_state:
        render_inference_result(st.session_state["explorer_result"])


def render_dataset_explorer() -> None:
    st.header("Dataset Explorer")
    missing = missing_task_files()
    if missing:
        st.info(
            "The TSRBench dataset was not found or is incomplete. Download it into "
            "`data/raw/tsrbench/` to explore observations."
        )
        st.write("Missing tasks: " + ", ".join(missing))
        return

    counts = cached_task_counts()
    total_observations = sum(counts.values())
    st.write(f"Total dataset observations: {total_observations}")

    selected_category = st.selectbox("Category", list(CATEGORIES))
    category_tasks = [item["task"] for item in TASKS if item["category"] == selected_category]
    selected_task = st.selectbox("Task", category_tasks)
    records = cached_load_task(selected_task)

    domains = sorted(
        {domain for record in records if (domain := observation_domain(record)) is not None}
    )
    selected_domain = "All"
    if domains:
        selected_domain = st.selectbox("Domain", ["All", *domains])

    matching = [
        (index, record)
        for index, record in enumerate(records)
        if selected_domain == "All" or observation_domain(record) == selected_domain
    ]
    st.write(f"Available observations: {len(matching)}")
    if not matching:
        st.info("No observations match the selected filters.")
        return

    selected_index = st.selectbox(
        "Observation index",
        [index for index, _ in matching],
    )
    record = records[selected_index]
    chart_file = chart_path_for_task(selected_task, selected_index)
    image_jpeg = load_chart_jpeg(chart_file)
    prepared_numerical = prepare_numerical_input(record, selected_task)
    prepared_visual = prepare_visual_input(
        record,
        selected_task,
        image_jpeg=image_jpeg,
        generate_chart=False,
    )
    prepared_multimodal = prepare_multimodal_input(
        record,
        selected_task,
        image_jpeg=image_jpeg,
        generate_chart=False,
    )
    timeseries, series_names = observation_series(record, selected_task)
    domain = observation_domain(record)

    st.write(f"Category: {selected_category}")
    st.write(f"Task: `{selected_task}`")
    st.write(f"Domain: {domain if domain is not None else 'N/A'}")
    st.write(f"Original index: {selected_index}")

    notes = prepared_multimodal["review_notes"]
    if notes:
        with st.expander("Methodological notes"):
            for note in notes:
                st.write(note)

    st.subheader("Question")
    st.write(observation_question(record, selected_task))

    st.subheader("Answer choices")
    render_choice_text(observation_choices(record, selected_task))

    st.subheader("Chart")
    if image_jpeg is None:
        st.info(missing_chart_message(chart_file))
    else:
        st.image(image_jpeg)

    st.write(f"Number of series: {len(timeseries)}")
    st.write(f"Series lengths: {[len(series) for series in timeseries]}")
    if series_names:
        st.write(f"Series names: {series_names}")
    else:
        st.write("Series names: missing in the original record")

    with st.expander("Complete numerical sequences"):
        st.text(prepared_multimodal["text_representation"])
    with st.expander("Model input preview"):
        numerical_tab, visual_tab, multimodal_tab = st.tabs(["Numerical", "Visual", "Multimodal"])
        with numerical_tab:
            st.text(prepared_numerical["prompt"])
        with visual_tab:
            st.text(prepared_visual["prompt"])
            if image_jpeg is None:
                st.info(missing_chart_message(chart_file))
            else:
                st.image(image_jpeg)
        with multimodal_tab:
            st.text(prepared_multimodal["prompt"])
            if image_jpeg is None:
                st.info(missing_chart_message(chart_file))
            else:
                st.image(image_jpeg)
    with st.expander("Ground truth"):
        st.json(ground_truth_payload(record, selected_task))
    with st.expander("Complete original JSON record"):
        st.text(json.dumps(record, ensure_ascii=False, indent=2))

    render_individual_inference(selected_task, selected_index, record)


def render_experiments() -> None:
    st.header("Experiments")
    credential_notice()
    missing = missing_task_files()
    if missing:
        st.info("The TSRBench dataset is required before experiments can be configured.")
        return

    model_label = st.selectbox("Model", list(MODEL_LABELS.values()), key="experiment_model")
    configuration_label = st.selectbox(
        "Configuration",
        list(CONFIGURATION_OPTIONS),
        index=list(CONFIGURATION_OPTIONS).index(CONFIGURATION_LABELS[DEFAULT_CONFIGURATION]),
        key="experiment_configuration",
    )
    category = st.selectbox("Category", ["All", *CATEGORIES], key="experiment_category")
    task_options = ["All"]
    if category == "All":
        task_options.extend(item["task"] for item in TASKS)
    else:
        task_options.extend(item["task"] for item in TASKS if item["category"] == category)
    task = st.selectbox("Task", task_options, key="experiment_task")
    observations = list_observations(category=category, task=task, domain="All")
    domains = sorted({item["domain"] for item in observations if item["domain"]})
    domain = st.selectbox("Domain", ["All", *domains], key="experiment_domain")
    limit_enabled = st.checkbox("Limit observations", value=False)
    limit = None
    if limit_enabled:
        limit = st.number_input("Observation limit", min_value=1, value=10, step=1)
    seed = st.number_input("Sampling seed", min_value=0, value=0, step=1)
    reuse_existing = st.checkbox("Reuse existing results", value=True, key="experiment_reuse")
    max_workers = st.number_input(
        "Parallel requests",
        min_value=1,
        max_value=20,
        value=3,
        step=1,
        help="Maximum number of simultaneously active API requests.",
        key="experiment_max_workers",
    )
    retry_ambiguous = False
    if reuse_existing:
        retry_ambiguous = bool(st.session_state.get("experiment_retry_ambiguous"))

    model = next(model_id for model_id, label in MODEL_LABELS.items() if label == model_label)
    configuration = CONFIGURATION_OPTIONS[configuration_label]
    filtered = list_observations(category=category, task=task, domain=domain)
    selected = select_observations(
        filtered, limit=int(limit) if limit is not None else None, seed=int(seed)
    )
    plan = plan_experiment(
        selected,
        model=model,
        configuration=configuration,
        reuse_existing=reuse_existing,
        retry_ambiguous=retry_ambiguous,
    )
    st.subheader("Execution summary")
    st.write(f"Selected observations: {plan['selected']}")
    st.write(f"Reusable predictions: {plan['reusable']}")
    st.write(f"New requests: {plan['new_requests']}")
    st.write(f"Safely retryable failures: {plan['retryable_failures']}")
    st.write(f"Ambiguous requests requiring confirmation: {plan['ambiguous']}")
    st.write(f"Missing charts: {plan['missing_images']}")
    st.write(f"Parallel requests: {int(max_workers)}")
    if plan["ambiguous"]:
        st.warning(
            "Some previous requests have an ambiguous outcome or billing status. "
            "They will not be retried unless you confirm."
        )
        retry_ambiguous = st.checkbox(
            "I confirm retrying ambiguous requests.",
            key="experiment_retry_ambiguous",
        )
        if retry_ambiguous:
            plan = plan_experiment(
                selected,
                model=model,
                configuration=configuration,
                reuse_existing=reuse_existing,
                retry_ambiguous=True,
            )
    st.write(
        "Estimated input tokens: "
        + (
            str(plan["estimated_input_tokens"])
            if plan["estimated_input_tokens"] is not None
            else "unavailable"
        )
    )
    st.write(
        "Estimated cost range: "
        + format_usd_range(plan["estimated_cost_usd_low"], plan["estimated_cost_usd_high"])
    )
    st.write(
        "Estimated remaining expenditure: "
        + format_usd_range(
            plan["estimated_remaining_expenditure_usd_low"],
            plan["estimated_remaining_expenditure_usd_high"],
        )
    )
    with st.expander("Cost estimation details"):
        for note in plan["estimate_notes"]:
            st.write(note)
    st.write("API execution mode: Standard Chat Completions")
    st.write(f"Selected model: {model_label}")
    st.write(f"Selected configuration: {configuration_label}")

    confirmed = True
    if plan["selected"] > 1:
        confirmed = st.checkbox("I confirm this multi-observation experiment.")
    run_disabled = (not credentials_ready() and plan["executable_requests"] > 0) or not confirmed
    if st.button("Run experiment", disabled=run_disabled):
        progress = st.progress(0.0)
        status = st.empty()

        def on_progress(update: dict) -> None:
            fraction = update["completed"] / update["total"] if update["total"] else 1.0
            progress.progress(fraction)
            remaining = (
                f"{update['remaining_seconds']:.1f}s"
                if update["remaining_seconds"] is not None
                else "unavailable"
            )
            throughput = (
                f"{update['inference_per_second']:.2f}/s"
                if update.get("inference_per_second") is not None
                else "unavailable"
            )
            active_ids = update.get("active_observation_ids") or []
            active_text = ", ".join(active_ids) if active_ids else "none"
            status.write(
                f"Completed {update['completed']} / {update['total']} "
                f"({fraction:.1%}). Active: {update.get('active', 0)}. "
                f"Active observations: {active_text}. "
                f"Remaining observations: {update.get('remaining', 0)}. "
                f"Current task: {update['current_task']}. "
                f"Correct: {update['correct']}. Incorrect: {update['incorrect']}. "
                f"Invalid: {update['invalid']}. Failed: {update['failed']}. "
                f"Reused: {update['reused']}. Throughput: {throughput}. "
                f"Elapsed: {update['elapsed_seconds']:.1f}s. "
                f"Remaining: {remaining}. Input tokens: {update['input_tokens']}. "
                f"Output tokens: {update['output_tokens']}. "
                f"Estimated execution cost: {format_usd(update['estimated_cost_usd'])}."
            )

        try:
            loaded = launch_experiment(
                model=model,
                configuration=configuration,
                reuse_existing=reuse_existing,
                selected=selected,
                filters={
                    "category": category,
                    "task": task,
                    "domain": domain,
                    "observation_limit": int(limit) if limit is not None else None,
                    "seed": int(seed),
                },
                max_workers=int(max_workers),
                enable_tracing=credentials_ready(),
                progress_callback=on_progress,
                retry_ambiguous=retry_ambiguous,
            )
        except ExperimentLockError:
            st.warning("Another experiment is already running. Wait for it to finish.")
        else:
            st.success(
                "Experiment "
                + loaded["experiment_id"]
                + " finished with status "
                + loaded["config"]["status"]
                + "."
            )


def _display_rows(rows: list[dict], accuracy_keys: list[str]) -> list[dict]:
    displayed = []
    for row in rows:
        item = dict(row)
        for key in accuracy_keys:
            if key in item:
                item[key] = (
                    format_accuracy(item[key]) if isinstance(item[key], float) else item[key]
                )
                if item[key] is None:
                    item[key] = "unavailable"
        displayed.append(item)
    return displayed


def render_results() -> None:
    st.header("Results")
    st.write(
        "Results are loaded from local experiment files. Viewing results does not run inference."
    )
    experiments = compatible_experiments(list_experiments())
    show_published = st.checkbox("Show published TSRBench results", value=False)
    compare_common = st.checkbox("Compare only common observations", value=False)

    selected_ids = st.multiselect(
        "Experiments to compare",
        [item["experiment_id"] for item in experiments],
        default=[item["experiment_id"] for item in experiments],
    )
    selected = [item for item in experiments if item["experiment_id"] in selected_ids]
    if selected and not dataset_revision_compatible(selected):
        st.warning("Selected experiments use different dataset revisions.")
    if selected and not evaluation_rules_compatible(selected):
        st.warning("Selected experiments use different evaluation rules.")

    observation_ids = common_observation_ids(selected) if compare_common and selected else None
    if observation_ids is not None:
        st.write(f"Comparable observations: {len(observation_ids)}")

    st.subheader("Summary")
    summary_rows = [experiment_summary_row(item, observation_ids) for item in selected]
    if summary_rows:
        display = _display_rows(
            summary_rows,
            [
                "perception_accuracy",
                "reasoning_accuracy",
                "prediction_accuracy",
                "decision_accuracy",
                "overall_accuracy",
                "coverage",
            ],
        )
        st.dataframe(display, use_container_width=True)
        st.download_button(
            "Export summary CSV",
            rows_to_csv(summary_rows),
            file_name="summary.csv",
            mime="text/csv",
        )
    else:
        st.info("No local experiments are available.")

    st.subheader("Detailed benchmark results")
    detailed_rows = [detailed_benchmark_row(item, observation_ids) for item in selected]
    if show_published:
        if observation_ids is not None or any(row["scope"] == "partial" for row in summary_rows):
            st.caption(
                "Published TSRBench scores are complete-benchmark references. "
                "They are not directly comparable with partial samples."
            )
        detailed_rows.extend(published_benchmark_rows())
    if detailed_rows:
        accuracy_keys = [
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
        ]
        display = []
        for row in detailed_rows:
            item = dict(row)
            for key in accuracy_keys:
                value = item.get(key)
                if isinstance(value, float) and item.get("source") == "experiment":
                    item[key] = format_accuracy(value)
                elif value is None:
                    item[key] = "unavailable"
            display.append(item)
        st.dataframe(display, use_container_width=True)
        st.download_button(
            "Export detailed CSV",
            rows_to_csv(detailed_rows),
            file_name="detailed_benchmark.csv",
            mime="text/csv",
        )
        if selected and show_published:
            st.caption("Published scores are directly comparable only for complete task scopes.")
    else:
        st.info("No detailed results to display.")

    st.subheader("Computational efficiency")
    efficiency_rows = [efficiency_row(item, observation_ids) for item in selected]
    if efficiency_rows:
        display_efficiency = []
        for row in efficiency_rows:
            item = dict(row)
            item["accuracy"] = format_accuracy(item.get("accuracy"))
            item["mean_latency_seconds"] = format_latency(item.get("mean_latency_seconds"))
            item["underlying_estimated_cost_usd"] = format_usd(
                item.get("underlying_estimated_cost_usd")
            )
            item["incremental_estimated_cost_usd"] = format_usd(
                item.get("incremental_estimated_cost_usd")
            )
            item["estimated_cost_per_evaluated_observation"] = format_usd(
                item.get("estimated_cost_per_evaluated_observation")
            )
            display_efficiency.append(item)
        st.dataframe(display_efficiency, use_container_width=True)
        st.download_button(
            "Export efficiency CSV",
            rows_to_csv(efficiency_rows),
            file_name="efficiency.csv",
            mime="text/csv",
        )
    else:
        st.info("No efficiency results to display.")

    st.subheader("Modality complementarity")
    st.write(
        "Oracle accuracy is the proportion of observations answered "
        "correctly by at least one of the Numerical and Visual configurations."
    )
    complementarity = modality_complementarity(selected, observation_ids)
    for message in complementarity["messages"]:
        st.info(message)
    for conflict in complementarity["conflicts"]:
        st.warning(conflict)
    for item in complementarity["excluded"]:
        st.caption(f"{item['model']}: excluded observations {item['excluded_observations']}.")

    overall_rows = complementarity["overall_rows"]
    if overall_rows:
        st.write("Overall complementarity")
        display_overall = []
        for row in overall_rows:
            item = dict(row)
            for key in COMPLEMENTARITY_PERCENT_KEYS:
                item[key] = format_percent(item.get(key))
            item["Oracle gap (pp)"] = format_percent(item.get("Oracle gap (pp)"))
            display_overall.append(item)
        st.dataframe(display_overall, use_container_width=True)
        st.download_button(
            "Export overall complementarity CSV",
            rows_to_csv(overall_rows),
            file_name="overall_complementarity.csv",
            mime="text/csv",
        )

        st.write("Complementarity by task")
        task_rows = complementarity["task_rows"]
        display_tasks = []
        for row in task_rows:
            item = dict(row)
            for key in COMPLEMENTARITY_PERCENT_KEYS:
                item[key] = format_percent(item.get(key))
            item["Oracle gap (pp)"] = format_percent(item.get("Oracle gap (pp)"))
            display_tasks.append(item)
        st.dataframe(display_tasks, use_container_width=True)
        st.download_button(
            "Export task complementarity CSV",
            rows_to_csv(task_rows),
            file_name="task_complementarity.csv",
            mime="text/csv",
        )


st.set_page_config(page_title="Time Series Reasoning", layout="wide")

st.title("Multimodal Time Series Agents")
st.markdown(
    "*Evaluation of Multi-Agent Multimodal Large Language Models "
    "for Time Series Understanding and Analysis*"
)
st.divider()

overview_tab, explorer_tab, experiments_tab, results_tab = st.tabs(
    ["Overview", "Dataset Explorer", "Experiments", "Results"]
)
with overview_tab:
    render_overview()
with explorer_tab:
    render_dataset_explorer()
with experiments_tab:
    render_experiments()
with results_tab:
    render_results()
