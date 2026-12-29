"""Single-call controls for length and retrieval ablations."""

from architectures.empathy_few_shot import (
    FEW_SHOT_TEMPLATE,
    SYSTEM_PROMPT,
    _format_examples,
)
from experiments.retrieval import global_top_k


async def generate_control(context, llm, examples, *, retrieval=False):
    system = SYSTEM_PROMPT.replace("1-3 sentences", "at most 15 words")
    if retrieval:
        system = SYSTEM_PROMPT.replace("1-3 sentences", "1-2 sentences") + (
            " Match the length of the reference examples below. Do NOT write long paragraphs."
        )
    prompt = FEW_SHOT_TEMPLATE.format(
        system=system,
        k=len(examples),
        examples=_format_examples(examples),
    )
    response = await llm.generate(
        prompt, f"Dialogue:\n{context}", max_tokens=256, temperature=0.1
    )
    return {"response": response, "llm_calls": 1, "retrieved_examples": examples}


async def retrieval_generator(context, llm, retriever, top_k):
    return await generate_control(context, llm, global_top_k(retriever, context, top_k), retrieval=True)
