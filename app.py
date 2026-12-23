import json

import streamlit as st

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


@st.cache_data
def cached_load_task(task: str) -> list[dict]:
    return load_task(task)


@st.cache_data
def cached_task_counts() -> dict[str, int]:
    return {item["task"]: len(load_task(item["task"])) for item in TASKS}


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
        "Numerical, Visual, and Multimodal input preparation is implemented. "
        "Iterative Multimodal and Multi-Agent remain planned research configurations. "
        "Inference has not been executed."
    )
    st.table(EXPERIMENTAL_CONFIGURATIONS)

    st.header("Implementation status")
    st.write(
        "Implemented: TSRBench dataset loading, persisted chart generation, "
        "Numerical, Visual, and Multimodal input preparation, and Dataset Explorer."
    )
    st.write(
        "Planned, not yet implemented: individual question inference, agent "
        "communication inspection, experiment configuration and execution, "
        "results analysis, and experiment history."
    )


def render_choice_text(choices: list | dict | None) -> None:
    if not choices:
        st.write("Answer choices are not stored in a separate field.")
        return
    st.text(format_choices(choices).rstrip())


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
        if selected_task == "abductive_reasoning":
            st.warning("Unresolved methodological issue.")
            for note in notes:
                st.write(note)
        else:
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


st.set_page_config(page_title="Time Series Reasoning", layout="wide")

st.title("Multimodal Time Series Agents")
st.markdown(
    "*Evaluation of Multi-Agent Multimodal Large Language Models "
    "for Time Series Understanding and Analysis*"
)
st.divider()

overview_tab, explorer_tab = st.tabs(["Overview", "Dataset Explorer"])
with overview_tab:
    render_overview()
with explorer_tab:
    render_dataset_explorer()
