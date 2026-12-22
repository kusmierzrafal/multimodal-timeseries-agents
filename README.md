# Multimodal Time Series Agents

Evaluation of Multi-Agent Multimodal Large Language Models for Time Series Understanding and Analysis.

## Research objective

This project investigates whether cooperation between specialized numerical and visual LLM agents improves time series reasoning accuracy compared with single-agent approaches. All planned configurations use the same vision-capable model.

## Dataset

The primary dataset is [TSRBench](https://huggingface.co/datasets/umd-zhou-lab/TSRBench), a multimodal benchmark with 4,125 time series reasoning problems from 14 domains. Tasks cover Perception, Reasoning, Prediction, and Decision-Making.

- Publication: [TSRBench, ICML 2026](https://proceedings.mlr.press/v306/yu26m.html)
- Repository: [tianyi-lab/TSRBench](https://github.com/tianyi-lab/TSRBench)
- Dataset: [umd-zhou-lab/TSRBench](https://huggingface.co/datasets/umd-zhou-lab/TSRBench)

## Planned experimental configurations

| ID | Configuration | Input representation | Model calls |
| --- | --- | --- | --- |
| S1 | Single agent | Numerical | 1 |
| S2 | Single agent | Visual | 1 |
| S3 | Single agent | Numerical and visual | 1 |
| S4 | Single multimodal agent with iterative verification | Numerical and visual | 3 |
| M1 | Two cooperating specialized agents | Numerical and visual | 3 |

These configurations are planned and have not been evaluated.

## Implementation status

Implemented:

- Python environment managed with uv
- Streamlit application shell showing the research objective and planned configurations

Planned:

- Dataset exploration
- Individual question inference
- Agent communication inspection
- Experiment configuration and execution
- Results analysis
- Experiment history

## Setup

Requires [uv](https://docs.astral.sh/uv/) and uv-managed CPython 3.12.15.

```bash
uv sync
uv run streamlit run app.py
```

## Tests and linting

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format .
```
