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

Numerical, Visual, and Multimodal baseline inference is implemented. Iterative Multimodal and Multi-Agent remain planned research configurations.

## Implementation status

Implemented:

- Python environment managed with uv
- Streamlit overview of the research objective and planned configurations
- Loading of the complete TSRBench dataset
- Persistent generation and reuse of TSRBench JPEG charts
- Task-aware preparation of Numerical, Visual, and Multimodal model inputs
- Dataset Explorer for categories, tasks, domains, charts, numerical sequences, and prepared inputs
- Individual inference, experiment execution, result reuse, interrupted-run continuation, and local results inspection

Planned:

- Iterative Multimodal and Multi-Agent inference
- Agent communication inspection

## Methodological notes

Numerical follows the original TSRBench text-only scripts, Visual follows the original visual-only scripts, and Multimodal follows the original multimodal scripts. Visual and Multimodal reuse the same persisted JPEG bytes.

Numerical keeps the original text-only precision and comma-separated values. The original `[::4]` and `[::6]` subsampling is disabled so every numerical observation is preserved. This is an intentional methodological deviation.

Dataset Explorer lists observation-specific notes for these original-method details in a collapsed Methodological notes expander:

- Perception records embed choices in the question and use `<ts><ts/>` placeholders. Numerical fills those placeholders with complete sequences. The original visual and multimodal scripts do not fill those placeholders or read a separate `choices` field.
- Forecasting records provide one series name for four channels. Numerical and Multimodal keep every channel and use the `Series N` fallback for unnamed channels. Visual lists only the original series names.
- Causal choices are adjacency matrices, and deductive choices repeat candidate series. Both are inserted with the original Python string formatting.
- Some numerical-reasoning records omit `name_of_series`. Numerical uses `Series N` fallbacks because the original text script requires that field.

Temporal and etiological charts omit `Time Stamps` and `Time` channels, matching the original chart filter. The text representation still includes those channels.

Abductive Numerical and Multimodal tables keep every win-probability sample. The post-critical sample is labeled `After critical event`, and each future timestamp is paired with the following sample. This is an intentional methodological deviation from the original TSRBench scripts, which iterate over timestamps and omit the last probability observation. Visual prompts and persisted charts are unchanged.

Ground-truth fields are excluded from prepared model inputs and shown only in the explorer.

Dataset Explorer and later inference reuse the persisted JPEG bytes. The explorer does not regenerate missing charts.

Adapted TSRBench code is covered by the upstream Apache License 2.0. A copy is included at `third_party/TSRBench/LICENSE`. That license applies to the adapted TSRBench material and does not assign a license to this project.

## Inference settings

Baseline inference uses the OpenAI Chat Completions Standard API with `gpt-6-luna` or `gpt-6.1-terra`. GPT-6 Luna experiments use Standard API exclusively. Batch API is not implemented. Prepared messages are reused unchanged. Visual and Multimodal requests send the persisted JPEG. Structured output requires `reasoning` and `answer`.

The Experiments tab **Parallel requests** control sets the maximum number of simultaneously active API requests. The default is 3 and the supported range is 1 to 20. A value of 1 keeps sequential execution. Worker count is execution metadata and does not change input fingerprints or invalidate compatible cached predictions. Dataset Explorer individual inference remains sequential.

Optional `OPENAI_RPM_LIMIT` and `OPENAI_TPM_LIMIT` values in `.env` set local requests-per-minute and estimated-tokens-per-minute budgets. They are unset by default and do not assume an account tier. When configured, workers share a conservative budget based on the existing token estimates. Provider rate-limit headers are used when the OpenAI SDK exposes them. Confirmed rate-limit rejections may be retried a small bounded number of times. Quota, billing, and authentication errors stop further scheduling.

`reasoning_effort` is `low` for Numerical, Visual, and Multimodal. The original text and vision scripts default to `low`, and the publication reports GPT-5 default low-reasoning. The original multimodal scripts default to `high` or `minimal`; using `low` keeps the three baseline configurations comparable.

The model aliases `gpt-6-luna` and `gpt-6.1-terra` are not pinned snapshots, so exact reproducibility cannot be guaranteed from the alias alone.

Pricing was verified on 2026-12-23 from [OpenAI API pricing](https://developers.openai.com/api/docs/pricing) and the [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching). Reported costs are estimates from API usage, not invoiced charges.

Pre-run token estimates count prepared prompt text with tiktoken `o200k_base`. That encoding is a labeled approximation because tiktoken 0.14.0 has no official `gpt-6-luna` or `gpt-6.1-terra` mapping. Request overhead is calibrated from the real Numerical call. Image tokens are estimated separately from persisted JPEG dimensions and are never counted from Base64 strings. Official image-token multipliers for GPT-6 Luna and GPT-6.1 Terra are unpublished, so image estimates use empirical calibration and low/central/high scenarios. Computed estimates are cached in `.cache/token_estimates.json` and invalidated when the dataset, charts, tokenizer, or input-preparation version changes.

Input tokens include ordinary input, cached reads, and cache writes. Cache-write tokens are billed at the cache-write rate instead of the ordinary input rate. Reasoning tokens are included in output tokens and are not billed twice. Historical records keep their original stored estimates; displayed and aggregated costs are recomputed from stored usage metadata when those fields are available.

## Results and accuracy

Local JSON and JSONL files under `experiments/` are the source of truth. Each experiment stores `config.json` and `results.jsonl`. Every execution creates a new experiment directory. All saved experiments belong to one shared research result pool. When **Reuse existing results** is enabled, compatible correct, incorrect, and invalid predictions are reused by default, including historical records that still contain a `purpose` field. That field is ignored when loading and reusing results. Reused predictions keep a reference to the original result, original cost, and original Langfuse trace ID, and they are not counted as new API calls.

Confirmed technical failures can be retried automatically when the previous request clearly did not complete. Requests with an ambiguous outcome or billing status are not repeated unless the retry is explicitly confirmed. Invalid model responses are preserved and reused; they are not repeated to obtain a valid answer. Disabling reuse runs fresh inference for every selected observation and never overwrites historical experiment files.

If execution is interrupted, run the same selection again with reuse enabled. Completed compatible predictions are discovered across previous experiments, and only missing or safely retryable requests are executed. An interrupted in-flight request keeps its input fingerprint and remains ambiguous until an explicit retry. Each completed observation is appended immediately to `results.jsonl` by a single coordinator thread. One local experiment may run at a time. The execution lock is acquired before a new experiment directory is created. A leftover lock from a terminated or zombie process is released automatically. A suspended live process still holds the lock. If another experiment is already running, Streamlit shows a warning and does not start a second run. HTTP read timeout is 180 seconds. Progress reports elapsed time and currently active observation IDs while waiting for responses. An interrupted HTTP request cannot always be cancelled without provider charges; already completed predictions remain saved. Timeout outcomes remain ambiguous and are not retried automatically.

Benchmark-compatible accuracy follows the original TSRBench convention: unparseable responses are excluded from the scored denominator. Strict accuracy counts invalid responses as incorrect. Coverage is successfully scored observations divided by selected observations. Missing results are shown as unavailable. When **Compare only common observations** is enabled, paired tables use the intersection of successfully scored observations. Original experiment coverage remains visible separately from that filtered subset.

Task scores are micro-averages over scored observations. Category and overall scores are also micro-averages, matching the original overall calculation of total correct divided by total scored. Perception subtasks use the dataset `category` field: Pattern Recognition, Noise Understanding, Anolmaly Detection, and Similarity Analysis.

Published GPT-5 Numerical, Visual, and Multimodal reference scores are stored in `published_tsrbench_results.json` from ICML 2026 Table 2. Those rows are published references, not experiments from this project. Direct comparison with published scores is appropriate only for complete compatible task scopes.

Compact thesis research files can be exported from explicitly selected experiments:

```bash
uv run python export_results.py \
  --experiments \
  20261226_102603_luna_numerical_0bb7738a \
  20261226_111217_luna_visual_80279341 \
  20261226_114842_luna_multimodal_b2bbbc81 \
  --output ../multimodal-timeseries-thesis/data/results
```

The exporter writes aggregate CSV and JSON files only. It does not copy raw responses, prompts, or credentials.

The Results tab also reports paired modality complementarity for selected Numerical and Visual experiments of the same model. Observations are matched by task and original index. Oracle accuracy is the proportion answered correctly by at least one of those two configurations. When Multimodal results are also selected, Multimodal accuracy and the Oracle gap use the same common successfully scored observations. Invalid, missing, failed, and in-flight predictions are excluded from the paired denominator. Published GPT-5 scores are not converted into Oracle values.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and uv-managed CPython 3.12.15.

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL`. Optional `OPENAI_RPM_LIMIT` and `OPENAI_TPM_LIMIT` may be set to local rate-limit budgets. The application loads `.env` without overriding existing environment variables. Dataset exploration and results inspection work without credentials. Real inference stays disabled until those variables are present.

```bash
uv sync
uv run python generate_charts.py
uv run streamlit run app.py
```

Individual inference is available in Dataset Explorer. Experiments run from the Experiments tab after an explicit confirmation for multi-observation runs. Interrupted runs are continued by repeating the same selection with **Reuse existing results** enabled.

Known limitations: Streamlit interruption cannot guarantee that an in-flight HTTP request is cancelled. Some rate-limit headers may be unavailable if the SDK response does not expose them. Local RPM/TPM limits use estimated tokens, not billed usage. Concurrent mocked timings are not OpenAI API performance measurements.

## Tests and linting

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format .
```

Ordinary tests use synthetic local fixtures and do not require the downloaded TSRBench dataset, API credentials, or network access. Tests that need the real dataset or historical experiment files skip when those files are absent.
