import streamlit as st

EXPERIMENTAL_CONFIGURATIONS = [
    {
        "ID": "S1",
        "Configuration": "Single agent",
        "Input representation": "Numerical",
        "Model calls": 1,
    },
    {
        "ID": "S2",
        "Configuration": "Single agent",
        "Input representation": "Visual",
        "Model calls": 1,
    },
    {
        "ID": "S3",
        "Configuration": "Single agent",
        "Input representation": "Numerical and visual",
        "Model calls": 1,
    },
    {
        "ID": "S4",
        "Configuration": "Single multimodal agent with iterative verification",
        "Input representation": "Numerical and visual",
        "Model calls": 3,
    },
    {
        "ID": "M1",
        "Configuration": "Two cooperating specialized agents",
        "Input representation": "Numerical and visual",
        "Model calls": 3,
    },
]

st.set_page_config(page_title="Time Series Reasoning", layout="wide")

st.title("Multimodal Time Series Agents")
st.markdown(
    "*Evaluation of Multi-Agent Multimodal Large Language Models "
    "for Time Series Understanding and Analysis*"
)
st.divider()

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
    "The following configurations are planned for the thesis experiments. "
    "They are listed here for reference and have not been implemented or executed."
)
st.table(EXPERIMENTAL_CONFIGURATIONS)

st.header("Implementation status")
st.write(
    "Implemented in this milestone: the project environment, this Streamlit "
    "application shell, and an overview of the planned experimental configurations."
)
st.write(
    "Planned, not yet implemented: dataset exploration, individual question "
    "inference, agent communication inspection, experiment configuration and "
    "execution, results analysis, and experiment history."
)
