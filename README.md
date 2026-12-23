# Multimodal Time Series Agents

Evaluation of Multi-Agent Multimodal Large Language Models for Time Series Understanding and Analysis.

## Research objective

This project investigates whether cooperation between specialized numerical and visual LLM agents improves time series reasoning accuracy compared with single-agent approaches. All planned configurations use the same vision-capable model.

## Dataset

The primary dataset is [TSRBench](https://huggingface.co/datasets/umd-zhou-lab/TSRBench), a multimodal benchmark with 4,125 time series reasoning problems from 14 domains. Tasks cover Perception, Reasoning, Prediction, and Decision-Making.

- Publication: [TSRBench, ICML 2026](https://proceedings.mlr.press/v306/yu26m.html)
- Repository: [tianyi-lab/TSRBench](https://github.com/tianyi-lab/TSRBench)
- Dataset: [umd-zhou-lab/TSRBench](https://huggingface.co/datasets/umd-zhou-lab/TSRBench)

The implementation loads all 12 TSRBench JSONL files from `data/raw/tsrbench/`.

Download the dataset and place the original files in this layout:

```text
data/raw/tsrbench/perception/perception.jsonl
data/raw/tsrbench/reasoning/causal_reasoning.jsonl
data/raw/tsrbench/reasoning/inductive_reasoning.jsonl
data/raw/tsrbench/reasoning/numerical_reasoning.jsonl
data/raw/tsrbench/reasoning/temporal_relation_reasoning.jsonl
data/raw/tsrbench/reasoning/etiological_reasoning.jsonl
data/raw/tsrbench/reasoning/abductive_reasoning.jsonl
data/raw/tsrbench/reasoning/deductive_reasoning.jsonl
data/raw/tsrbench/prediction/time_series_forecasting.jsonl
data/raw/tsrbench/prediction/event_prediction.jsonl
data/raw/tsrbench/decision/qualitative_decision.jsonl
data/raw/tsrbench/decision/quantitative_decision.jsonl
```

Generate persisted charts after the dataset is in place:

```bash
uv run python generate_charts.py
```

Charts are saved as `data/charts/{category}/{task}/{original_index:04d}.jpg`. Interrupted runs can be resumed with the same command; valid existing JPEGs are skipped. To regenerate every chart:

```bash
uv run python generate_charts.py --force
```

## Planned experimental configurations

| Configuration | Input representation | Model calls |
| --- | --- | --- |
| Numerical | Numerical | 1 |
| Visual | Visual | 1 |
| Multimodal | Numerical and visual | 1 |
| Iterative Multimodal | Numerical and visual | 3 |
| Multi-Agent | Numerical and visual | 3 |

Numerical, Visual, and Multimodal input preparation is implemented. Iterative Multimodal and Multi-Agent remain planned research configurations. These configurations have not been evaluated.

## Implementation status

Implemented:

- Python environment managed with uv
- Streamlit overview of the research objective and planned configurations
- Loading of the complete TSRBench dataset
- Persistent generation and reuse of TSRBench JPEG charts
- Task-aware preparation of Numerical, Visual, and Multimodal model inputs
- Dataset Explorer for categories, tasks, domains, charts, numerical sequences, and prepared inputs

Planned:

- Individual question inference
- Agent communication inspection
- Experiment configuration and execution
- Results analysis
- Experiment history

## Methodological notes

Numerical follows the original TSRBench text-only scripts, Visual follows the original visual-only scripts, and Multimodal follows the original multimodal scripts. Visual and Multimodal reuse the same persisted JPEG bytes.

Numerical keeps the original text-only precision and comma-separated values. The original `[::4]` and `[::6]` subsampling is disabled so every numerical observation is preserved. This is an intentional methodological deviation.

Dataset Explorer lists observation-specific notes for these original-method details in a collapsed Methodological notes expander:

- Perception records embed choices in the question and use `<ts><ts/>` placeholders. Numerical fills those placeholders with complete sequences. The original visual and multimodal scripts do not fill those placeholders or read a separate `choices` field.
- Forecasting records provide one series name for four channels. Numerical and Multimodal keep every channel and use the `Series N` fallback for unnamed channels. Visual lists only the original series names.
- Causal choices are adjacency matrices, and deductive choices repeat candidate series. Both are inserted with the original Python string formatting.
- Some numerical-reasoning records omit `name_of_series`. Numerical uses `Series N` fallbacks because the original text script requires that field.

Temporal and etiological charts omit `Time Stamps` and `Time` channels, matching the original chart filter. The text representation still includes those channels.

The unresolved abductive alignment issue remains visible: records contain one more win-probability sample than event timestamps. The original Numerical and Multimodal text tables iterate over timestamps and therefore omit the last win-probability point. Visual has no win-probability table. Charts still plot the complete win-probability sequences.

Ground-truth fields are excluded from prepared model inputs and shown only in the explorer.

Dataset Explorer and later inference reuse the persisted JPEG bytes. The explorer does not regenerate missing charts.

Adapted TSRBench code is covered by the upstream Apache License 2.0. A copy is included at `third_party/TSRBench/LICENSE`. That license applies to the adapted TSRBench material and does not assign a license to this project.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and uv-managed CPython 3.12.15.

```bash
uv sync
uv run python generate_charts.py
uv run streamlit run app.py
```

## Tests and linting

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format .
```
