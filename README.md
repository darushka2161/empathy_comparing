# Empathy Multiagent

Comparison of multi-agent architectures for generating empathetic responses on **EmpatheticDialogues** and **ESConv**. See [paper experiments](#paper-experiments) for the review workflows.

---

## Repository Structure

```
empathy_comparing/
├── experiment.ipynb            # Notebook: legacy single-architecture runs
│
└── empathy_multiagent/
    ├── run_experiment.py       # Main experiment runner
    ├── serve_local.py          # Launch local vLLM server
    ├── build_index.py          # Build FAISS index (required for RAG/MAS-C/TRACE)
    ├── requirements.txt
    ├── .env.example            # Environment variables template
    │
    ├── src/
    │   ├── config.py           # MODEL_REGISTRY — available models and parameters
    │   ├── llm_factory.py      # Async LLM client (OpenAI-compatible API)
    │   ├── load_dataset.py     # Load EmpatheticDialogues from HuggingFace
    │   ├── metrics.py          # BLEU, ROUGE, BERTScore, Accuracy, AvgLen
    │   └── fixed_few_shot.py   # Few-shot example selection from the train split
    │
    ├── architectures/
    │   ├── empathy_zero_shot.py      # 1 LLM call, no examples
    │   ├── empathy_zero_shot_short.py# 1 LLM call, response ≤ 15 words
    │   ├── empathy_few_shot.py       # 1 LLM call + 3 random examples
    │   ├── empathy_ektc.py           # emotion → knowledge → reflection → response (2–3 LLM calls + optional tool)
    │   ├── empathy_chain.py          # 4 calls, 5 fixed examples
    │   ├── empathy_debate.py         # 3 debater agents + arbiter (5 calls)
    │   ├── empathy_loop.py           # iterative refinement (5–11 calls)
    │   ├── empathy_rag.py            # RAG + FAISS (3 calls)
    │   ├── empathy_mas_c.py          # multi-agent selector: planner + 2×generator (5 calls)
    │   ├── empathy_trace.py          # TRACE (Liu et al., 2025): 4 calls + RAG
    │   ├── empathy_insideout.py      # InsideOut (ACL 2024): 4 emotion agents + aggregator (6 calls)
    │   └── chain_of_empathy.py       # CBT-style reasoning before response (1 call)
    │
    ├── experiments/                 # Paper suites, retrieval controls, blinded evaluation
    ├── analysis/ratings/            # Paired ratings and pilot diagnostics
    ├── analysis/
    │   ├── compare_results.py        # Summary table across all outputs/
    │   ├── recompute_metrics.py      # Recompute metrics without rerunning inference
    │   ├── plot_architectures.py     # Bar charts per architecture
    │   └── experiment_k_rag.py       # Experiment: effect of RAG k on quality
    │
    ├── outputs/                      # JSON experiment results (auto-generated)
    └── retriever_cache/              # FAISS index (generated via build_index.py)
```

---

## Installation

```bash
cd empathy_multiagent
pip install -r requirements.txt
```

For local inference with vLLM (requires GPU):

```bash
pip install vllm
```

---

## Environment Setup

```bash
cp empathy_multiagent/.env.example empathy_multiagent/.env
```

`.env.example` already contains `LOCAL_API_KEY=EMPTY` — no changes needed for local vLLM.

---

## Running Experiments

### Using the Notebook

Open `experiment.ipynb` — it contains an automated pipeline for running all architectures on each model.

### Manual Run

```bash
cd empathy_multiagent
python run_experiment.py --model <MODEL> --arch <ARCH> [--limit N] [--no-bertscore]
```

| Argument | Description |
|---|---|
| `--model` | Model key from `src/config.py` |
| `--arch` | Architecture name (see list below) |
| `--limit N` | Number of dialogues to process (default: all eligible items) |
| `--no-bertscore` | Skip BERTScore computation (faster, no GPU required) |

**Example:**

```bash
python run_experiment.py --model mistral-small-3.2 --arch empathy_chain --limit 50
```

Results are saved to `outputs/<model>_<arch>.json`. If the run is interrupted, it resumes automatically — completed examples are not reprocessed.

---

## Architectures with RAG

Before running `empathy_rag`, `empathy_mas_c`, or `empathy_trace` for the first time, build the FAISS index (~2 min):

```bash
cd empathy_multiagent
python build_index.py
```

---

## Local Inference (vLLM)

```bash
# Terminal 1: launch the server
cd empathy_multiagent
python serve_local.py --model mistral-small-3.2

# Terminal 2: run the experiment
python run_experiment.py --model mistral-small-3.2 --arch empathy_chain --limit 50
```

Available `serve_local.py` flags: `--port`, `--gpu-memory-utilization`, `--tensor-parallel-size`, `--max-model-len`, `--dtype`.

---

## Available Models

| Key | Model | Size |
|---|---|---|
| `mistral-small-3.2` | mistralai/Mistral-Small-3.2-24B-Instruct-2506 | 24B |
| `qwen3-32b-local` | Qwen/Qwen3-32B | 32B |
| `llama-3.1-8b-local` | meta-llama/Llama-3.1-8B-Instruct | 8B |

To add a new model, add an entry to `MODEL_REGISTRY` in `src/config.py`.

---

## Analysing Results

```bash
cd empathy_multiagent

# Summary table and CSV across all outputs/
python analysis/compare_results.py

# Recompute metrics without rerunning inference
python analysis/recompute_metrics.py [--no-bertscore]
```
## Paper experiments

Run the following commands from `empathy_multiagent/` with the environment above.
Use a fresh output directory for each checkpoint, prompt revision and dataset revision.
The original single-architecture CLI remains available. The suites below describe
the current implementation. They cannot establish which historical prompts or
sample IDs produced a published number.

| Manuscript | Command group | Conditions |
|---|---|---|
| Tables 2–3 | `main`, single CLI | Eight ED systems. Use `--arch chain_of_empathy` for the extra CoE row. External scores come from the cited papers. |
| Table 5 | `components` | A (full), D (no examples), no_planner, no_selector |
| Table 6 | `retrieval` | A/B/C/D and one-call retrieval_generator |
| Table 7 | `length` | Full MAS, capped Zero-shot and capped Few-shot |
| Table 8 | suite call logs | Token means where the serving API supplies usage |
| Tables 9–12 | single CLI, `main` | Emotion accuracy via single CLI, generation metrics via either workflow |
| Tables 13–14 | `transfer` | Seven systems on ESConv, ED index unchanged |
| Table 15 | `analysis.ratings` | Two private rating files, never required for inference |

### Generation

```bash
MODEL=mistral-small-3.2
python build_index.py
# Start python serve_local.py --model mistral-small-3.2 in another terminal.
python analysis/experiment_k_rag.py --model "$MODEL" --split valid
for SUITE in components retrieval length main transfer; do
  python -m experiments.run "$SUITE" --model "$MODEL" --out "outputs/$MODEL/$SUITE"
done
```

Use `--split test` only for
sensitivity analysis. The validation grid uses EmpathyRAG. RAG and MAS default
to k=10 (Llama), 7 (Mistral), 2 (Qwen). TRACE uses k=2, with a shared ED
retriever and a 15-word prompt. The local EKTC tool runs five COMET relations.

Use `--prepare-only` to record the manifest without calling a model, `--limit 5`
for a smoke test or `--ids path.json` for a JSON array of unique IDs in order.
Components and retrieval default to the same **new** 100-item sample (seed 42).
Other suites default to all eligible items. The local ED snapshot yielded 2,540
eligible last-listener replies from 2,542 IDs, versus 2,547 reported in the paper.
Check the manifest against historical data before claiming exact reproduction.
ESConv uses thu-coai/esconv test, one target per sys turn with a nonempty
history (2,801 in 195 dialogues). IDs end in the one-based eligible target
number. No future turns, situation descriptions or strategy labels enter generation.

The runner appends per-condition JSONL, skips completed items on restart and
records the actual API messages, decoding options and usage when supplied.
Keep these files private. The current selector prompt in
[empathy_mas_c.py](empathy_multiagent/architectures/empathy_mas_c.py)
is reconstructed from the rebuttal. The historical template is unavailable.
The emotion prompt is shared with EmpathyChain. The selector may refine its
chosen candidate. No-selector still runs both generators and returns Comfort.
No-planner removes the plan instructions but retains demonstrations.

A searches the predicted emotion shard. B merges the top k from every shard
for an exact global top k. C samples ED train replies without replacement,
matching the word counts of the saved A examples per item. D removes examples
from both the planner and generators. The one-call baseline uses global retrieval
and the capped Few-shot template, without emotion classification or planning.

### Metrics and uncertainty

```bash
python -m analysis.evaluate "outputs/$MODEL/retrieval" --out "outputs/$MODEL/retrieval/stats"
# Alternatively pass two or more complete legacy JSON outputs with distinct names.
python -m unittest discover -s tests
```

Repeat for each suite and model. The analysis rejects incomplete or mismatched
ID sets and references. `items.json` contains raw BERTScore-F and word counts
for replies and demonstrations. `summary.json` contains corpus metrics and
left-minus-right differences (BS-F ×1000). The current protocol uses 10,000
paired bootstrap resamples for percentile 95% CIs and a two-sided paired sign
permutation test with a plus-one correction (`--repeats`, `--seed`, default 42).
Resample whole dialogues, retaining item weighting for ESConv. BH adjusts
p-values across the contrasts of one invocation. See `analysis/evaluate.py`
for planned contrasts. Main, transfer and custom files use all pairs.
This is a new protocol. Historical bootstrap settings were not recovered.

### Independent rating workflow

Generate the same ED inputs for MAS and a preselected strong capped baseline.
Use separate folders and different random seeds per independent rater.

```bash
R="outputs/$MODEL/length"
python -m experiments.blind "$R/empathy_mas_c.jsonl" "$R/empathy_zero_shot_short.jsonl" --seed 41 --out outputs/rater1
python -m experiments.blind "$R/empathy_mas_c.jsonl" "$R/empathy_zero_shot_short.jsonl" --seed 73 --out outputs/rater2
# After both raters return their independently completed CSV files
python -m analysis.ratings.report outputs/rater1/ratings.csv outputs/rater2/ratings.csv
```

Provide only each randomized ratings.csv to its rater. Keep private.json local.
Rate each reply from 1 (poor) to 5 (excellent) for recognition of feelings,
contextual relevance, conversational naturalness and helpfulness. Use 3 for
partial fulfillment. Do not show references or model identities. The export
prepares a study. Independent ratings require actual raters.

The report also accepts two original XLSX files (sheet esconv_review, columns
A–I in order: ID, context, reference, anonymous label, response, four scores).
It checks the paired inputs, preserves half points and computes quadratic
Cohen's kappa per criterion. File agreement alone cannot verify independence.

```bash
python -m analysis.ratings.pilot /path/first.xlsx /path/second.xlsx --out outputs/pilot
python -m analysis.disagreements "outputs/$MODEL/retrieval/stats/items.json" /path/ratings.json "outputs/$MODEL/retrieval/"*.jsonl > outputs/cases.jsonl
```

The first command matches ESConv contexts and compares pilot empathy with
BERTScore-F. The second takes scores from the same run and a JSON array with
conv_id, variant, generated_response and numeric judge and/or human empathy.
Use identical outputs and rating coverage. Never pair ED judge scores with
ESConv ratings. Inspect reversals as qualitative examples, not evidence that
one metric is more accurate. Keep raw text, private keys and ratings out of Git.
