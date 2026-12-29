# Blind evaluation for Table 4

Run from `empathy_multiagent/`. Use the same 100 ED dialogue IDs for LLaMA,
Mistral and Qwen. Each model contributes one reply per dialogue from
EmpathyChain, Few-shot, EmpathyMAS, EmpathyRAG and Zero-shot.

Create `outputs/judge_local/candidates.jsonl` with these fields per row.

| Field | Values |
|---|---|
| model | llama, mistral, qwen |
| variant | empathy_chain, empathy_few_shot, empathy_mas_c, empathy_rag, empathy_zero_shot |
| conv_id | ED conversation ID |
| context | Full conversation before the target reply |
| gold_response | Reference listener reply |
| generated_response | Candidate reply |

### Local evaluation

Use the [DeepSeek-V3.1 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V3.1)
on a host with enough accelerator memory. Start vLLM in a separate terminal.
Adjust tensor parallelism to the hardware. This example uses eight devices.

```bash
python serve_local.py --model deepseek-v3.1 --tensor-parallel-size 8 --dtype auto
```

In a second terminal, run the evaluator and generate the report.

```bash
python -m analysis.judge.local outputs/judge_local
python -m analysis.judge.report outputs/judge_local
```

The evaluator connects to vLLM on the loopback interface. It shuffles distinct
inputs with seed 42, hides system identities and shares one rating across
identical inputs. It uses the non-thinking template, temperature 0, top-p 1
and one structured completion per input. The six examples in `rubric.md`
anchor the four scales. The full dialogue and reference accompany each reply.

Rerun the same command after interruption. Validated ratings are saved to
`ratings.jsonl` after each completion. Use a fresh folder for a new checkpoint
or prompt. Archived results can be checked using their original `protocol.json`
with the model identifier and decoding options used to construct the input keys.
A local rerun may produce different scores.

The report checks the full paired sample and all four integer ratings before
writing `table4.csv` and `details.csv`. Overall is the arithmetic mean of the
four ratings. Aggregate scores use unrounded values. Keep raw text and evaluation logs local.

### Paired significance tests

Run `python -m analysis.judge.significance outputs/judge_local` to regenerate
the summary and write `table4_tests.csv`. The difference is left minus right.
Each backbone has one Benjamini–Hochberg family of 40 tests covering all ten
system pairs and all four criteria. The two-sided sign-flip test counts all
possible signed sums exactly. Unadjusted percentile confidence intervals use
10,000 paired dialogue resamples with seed 42. The paper marks only the
comparisons against EmpathyMAS. Overall is descriptive.
