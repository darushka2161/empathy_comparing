# Empathy Multiagent

Comparison of multi-agent architectures for generating empathetic responses on **EmpatheticDialogues** and **ESConv**. See [paper experiments](#paper-experiments) for the review workflows.

---

## Repository Structure

```
empathy_comparing/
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
    │   ├── recompute_metrics.py      # Recompute metrics in place without inference or BERTScore
    │   ├── plot_architectures.py     # EmpathyChain and EmpathyRAG diagrams
    │   └── experiment_k_rag.py       # Experiment: effect of RAG k on quality
    │
    ├── data/esconv_pilot_ratings.xlsx # Table 15 ratings
    ├── outputs/                      # JSON experiment results (auto-generated)
    └── retriever_cache/              # FAISS index (generated via build_index.py)
```

---

## Setup

Start at the repository root in each new terminal. Enter the project directory
once and run the remaining commands there.

```bash
cd empathy_multiagent
```

Install the dependencies in a Python 3.11 environment. The local client reads
`LOCAL_API_KEY=EMPTY` from the example configuration. Keep any existing `.env`.

```bash
python -m pip install -r requirements.txt
if [ ! -f .env ]; then cp .env.example .env; fi
```

## Local inference

In terminal 1, install vLLM in a GPU environment and start the server.

```bash
python -m pip install vllm
python serve_local.py --model mistral-small-3.2
```

In terminal 2, enter `empathy_multiagent/` from the repository root as above.
Use the same model key as the running server. For example, run EmpathyChain
on the first 50 eligible ED dialogues.

```bash
python run_experiment.py --model mistral-small-3.2 --arch empathy_chain --limit 50
```

Omit `--limit` to process all eligible examples. Use `--no-bertscore` to skip
BERTScore or `python run_experiment.py --help` to list architectures and options.
The CLI saves JSON checkpoints in `outputs/`. Rerunning the same command resumes
a partial run. Output names for retrieval systems include the retrieval depth.
EmpathyMAS also includes the selector version in its output name.

Build the ED training index before running EmpathyRAG, EmpathyMAS or TRACE.

```bash
python build_index.py
```

Available `serve_local.py` flags: `--port`, `--gpu-memory-utilization`, `--tensor-parallel-size`, `--max-model-len`, `--dtype`.

---

## Available Models

| Key | Model | Size |
|---|---|---|
| `mistral-small-3.2` | mistralai/Mistral-Small-3.2-24B-Instruct-2506 | 24B |
| `qwen3-32b-local` | Qwen/Qwen3-32B | 32B |
| `llama-3.1-8b-local` | meta-llama/Llama-3.1-8B-Instruct | 8B |

The [DeepSeek-V3.1 judge](https://huggingface.co/deepseek-ai/DeepSeek-V3.1) runs separately from the generation models. See the [local evaluation instructions](empathy_multiagent/analysis/judge/README.md).

To add a new model, add an entry to `MODEL_REGISTRY` in `src/config.py`.

---

## Analysing Results

```bash
# Summarize single-architecture JSON files in outputs/summary.csv
python analysis/compare_results.py

# Recompute metrics in place without inference or BERTScore
python analysis/recompute_metrics.py --no-bertscore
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
| Table 4 | [analysis.judge](empathy_multiagent/analysis/judge/README.md) | Blind DeepSeek Chat V3.1 ratings on 100 ED dialogues across five systems and three backbones |
| Table 5 | `components` | A (full), D (no examples), no_planner, no_selector |
| Table 6 | `abcd` (LLaMA, Qwen), `retrieval` (Mistral) | A/B/C/D plus one-call retrieval_generator on Mistral |
| Table 7 | `length` | Full MAS, capped Zero-shot and capped Few-shot |
| Table 8 | suite call logs | Token means where the serving API supplies usage |
| Tables 9–12 | single CLI, `main` | Emotion accuracy via single CLI, generation metrics via either workflow |
| Tables 13–14 | `transfer` | Seven systems on ESConv, ED index unchanged |
| Table 15 | `analysis.ratings` | [ESConv pilot ratings](empathy_multiagent/data/esconv_pilot_ratings.xlsx), 79 contexts × 7 systems |

### Generation

Run these commands in terminal 2 after building the index. Set `MODEL` to the server model.

```bash
MODEL=mistral-small-3.2
# Select the Table 6 conditions for this backbone.
RETRIEVAL=abcd
if [ "$MODEL" = mistral-small-3.2 ]; then RETRIEVAL=retrieval; fi
python analysis/experiment_k_rag.py --model "$MODEL" --split valid
for SUITE in components "$RETRIEVAL" length main transfer; do
  python -m experiments.run "$SUITE" --model "$MODEL" --out "outputs/$MODEL/$SUITE"
done
```

Use `--split test` only for
sensitivity analysis. The validation grid uses EmpathyRAG. RAG and MAS default
to k=10 (Llama), 7 (Mistral), 2 (Qwen). TRACE uses k=2, with a shared ED
retriever and a 15-word prompt. The local EKTC tool runs five COMET relations.

Use `--prepare-only` to record the manifest without calling a model, `--limit 5`
for a smoke test or `--ids path.json` for a JSON array of unique IDs in order.
The `components`, `abcd` and `retrieval` suites use the same 100-item sample by default (seed 42).
Other suites default to all eligible items. The local ED snapshot yielded 2,540
eligible last-listener replies from 2,542 IDs, as reported in Appendix A.
Check the manifest against historical data before claiming exact reproduction.
ESConv uses thu-coai/esconv test, one target per sys turn with a nonempty
history (2,801 in 195 dialogues). IDs end in the one-based eligible target
number. No future turns, situation descriptions or strategy labels enter generation.

The runner appends per-condition JSONL, skips completed items on restart and
records the actual API messages, decoding options and usage when supplied.
Keep these files private. The updated selector in
[empathy_mas_c.py](empathy_multiagent/architectures/empathy_mas_c.py)
builds on the reconstruction from the rebuttal. The historical template is unavailable.
Version `select_and_refine_specific_v1` prompts both generators for 1–2 sentences
grounded in a specific detail. It asks the selector to prefer the less formulaic
candidate when both fit. Use a fresh output directory for this version.
The emotion prompt is shared with EmpathyChain. The selector may refine its
chosen candidate. No-selector skips Explore and the selector, returning Comfort directly (3 LLM calls).
No-planner removes the plan instructions but retains demonstrations.

A searches the predicted emotion shard. B merges the top k from every shard
for an exact global top k. C samples ED train replies without replacement,
matching the word counts of the saved A examples per item. D removes examples
from both the planner and generators. The one-call baseline uses global retrieval
and a 1–2 sentence Few-shot prompt without emotion classification or planning.

### Metrics and uncertainty

```bash
python -m analysis.evaluate "outputs/$MODEL/$RETRIEVAL" --out "outputs/$MODEL/$RETRIEVAL/stats"
# Alternatively pass two or more complete legacy JSON outputs with distinct names.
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

Reproduce Table 15 from the combined workbook, running from `empathy_multiagent/`:

```bash
python -m analysis.ratings.report data/esconv_pilot_ratings.xlsx
```

The report reads Annotator 1 and Annotator 2 directly and excludes the derived
Mean sheet. Codes A–G denote TRACE, InsideOut, EmpathyMAS, Zero-shot, EmpathyRAG,
Few-shot and EmpathyChain, respectively.

The report also accepts two original XLSX files (sheet esconv_review, columns
A–I in order: ID, context, reference, anonymous label, response, four scores).
It checks the paired inputs, preserves half points and computes quadratic
Cohen's kappa per criterion. File agreement alone cannot verify independence.

```bash
python -m analysis.ratings.pilot data/esconv_pilot_ratings.xlsx --out outputs/pilot
python -m analysis.disagreements "outputs/$MODEL/$RETRIEVAL/stats/items.json" /path/ratings.json "outputs/$MODEL/$RETRIEVAL/"*.jsonl > outputs/cases.jsonl
```

The first command matches ESConv contexts and compares pilot empathy with
BERTScore-F. The second takes scores from the same run and a JSON array with
conv_id, variant, generated_response and numeric judge and/or human empathy.
Use identical outputs and rating coverage. Never pair ED judge scores with
ESConv ratings. Inspect reversals as qualitative examples, not evidence that
one metric is more accurate. Keep new participant exports and private keys out of Git.
