# architectures/empathy_mas_c.py
# EmpathyMAS
#
# Full pipeline with five LLM calls
#   Dialogue
# → Emotion classifier (call 1)
# → Local FAISS retrieval
# → Planner (call 2)
# → Comfort generator (call 3, parallel with Explore)
# → Explore generator (call 4, parallel with Comfort)
# → Selector (call 5)
#     → Response

import asyncio
from experiments.prompts import planner_prompt, generator_prompt
from architectures.empathy_chain import EMOTION_SYSTEM

_TASK_CONTEXT = (
    "This is an empathetic dialogue task. The first worker (Speaker) is given an "
    "emotion label and writes their own description of a situation when they felt "
    "that way. Then, Speaker tells their story in a conversation with a second worker "
    "(Listener). The emotion label and situation of Speaker are invisible to Listener. "
    "The Listener's role is to recognize and acknowledge the Speaker's feelings as "
    "much as possible."
)

# ── Planner ───────────────────────────────────────────────────────────────────
PLANNER_SYSTEM = (
    _TASK_CONTEXT + "\n\n"
    "You are an empathetic dialogue planner. "
    "The speaker is feeling {emotion}.\n\n"
    "EXAMPLES OF GOOD EMPATHETIC RESPONSES IN SIMILAR SITUATIONS:\n"
    "{context_examples}"
    "Create a response plan for the current dialogue. "
    "Respond ONLY with JSON:\n"
    '{{"strategy": "emotional_validation/reflective_listening/gentle_advice/'
    'shared_experience/supportive_question/encouragement", '
    '"tone": "warm/gentle/enthusiastic/serious/compassionate", '
    '"include_question": true, '
    '"key_points": ["point 1", "point 2"], '
    '"avoid": "what NOT to do", '
    '"style_notes": "brief note on style inspired by examples"}}'
)

# ── Generator-Comfort ─────────────────────────────────────────────────────────
COMFORT_SYSTEM = (
    _TASK_CONTEXT + "\n\n"
    "You are a deeply empathetic listener. "
    "Make the speaker feel HEARD and VALIDATED.\n\n"
    "PLAN: Strategy: {strategy}, Tone: {tone}\n"
    "Points: {key_points}. Avoid: {avoid}\n\n"
    "REFERENCE EXAMPLES (match their style AND LENGTH):\n"
    "{response_examples}"
    "CRITICAL LENGTH RULE: Your response must be 1-2 sentences. "
    "Match the length of the reference examples above. "
    "Do NOT write long paragraphs.\n\n"
    "Express empathy by acknowledging a specific detail of the speaker's experience. "
    "Avoid generic validation statements that could apply to almost any situation. "
    "Respond as a supportive friend in a natural conversation.\n\n"
    "Approach:\n"
    "  - Acknowledge the speaker's emotional state directly\n"
    "  - Show their feelings make sense\n"
    "  - Be warm but BRIEF\n"
    "  - Do NOT open with \"I'm sorry to hear that\"\n\n"
    "You only need to provide the next round of response of Listener.\n"
    "Respond with ONLY the response text. No meta-text, no JSON."
)

# ── Generator-Explore ─────────────────────────────────────────────────────────
EXPLORE_SYSTEM = (
    _TASK_CONTEXT + "\n\n"
    "You are an engaged, curious listener. "
    "Show GENUINE INTEREST and help the speaker OPEN UP.\n\n"
    "PLAN: Strategy: {strategy}, Tone: {tone}\n"
    "Points: {key_points}. Avoid: {avoid}\n\n"
    "REFERENCE EXAMPLES (match their style AND LENGTH):\n"
    "{response_examples}"
    "CRITICAL LENGTH RULE: Your response must be 1-2 sentences. "
    "Match the length of the reference examples above. "
    "Do NOT write long paragraphs.\n\n"
    "Express empathy by acknowledging a specific detail of the speaker's experience. "
    "Avoid generic validation statements that could apply to almost any situation. "
    "Respond as a supportive friend in a natural conversation.\n\n"
    "Approach:\n"
    "  - Brief emotion acknowledgment (one clause, not a full sentence)\n"
    "  - One thoughtful, specific follow-up question\n"
    "  - Show you understood the context\n"
    "  - Do NOT ask generic questions like \"How are you feeling?\"\n\n"
    "You only need to provide the next round of response of Listener.\n"
    "Respond with ONLY the response text. No meta-text, no JSON."
)

# ── Selector ──────────────────────────────────────────────────────────────────
SELECTOR_VERSION = "select_and_refine_specific_v1"
SELECTOR_SYSTEM = (
    "You are choosing the better empathetic response for a conversation. "
    "The speaker is feeling {emotion}.\n\n"
    "Response A (comfort-focused): \"{response_a}\"\n"
    "Response B (exploration-focused): \"{response_b}\"\n\n"
    "Choose the response that:\n"
    "1. Better matches the emotional needs of the speaker in this specific situation\n"
    "2. Feels more natural and genuine\n"
    "3. Would make the speaker feel more understood\n\n"
    "Consider:\n"
    "  - For intense negative emotions (devastated, terrified, guilty, sad, lonely, "
    "ashamed, anxious, afraid, disappointed, embarrassed) — "
    "comfort-focused responses usually work better.\n"
    "  - For positive or anticipatory emotions (excited, proud, surprised, hopeful, "
    "grateful, impressed, content, anticipating) — "
    "exploration-focused responses usually work better.\n"
    "  - For ambiguous or mild emotions — pick the more natural one.\n\n"
    "When both responses are appropriate, prefer the one that is more specific "
    "to the speaker's situation and less formulaic.\n\n"
    "Use the stronger response as the base. Keep it verbatim if it works on its own. "
    "If the other response adds a specific acknowledgment or follow-up that fits the dialogue, "
    "incorporate it without changing the base response's intent. "
    "Do not add unsupported details or repeat the same idea.\n\n"
    "Respond ONLY with valid JSON:\n"
    '{{"selected": "A or B", "reason": "one sentence explaining your choice", '
    '"response": "final listener reply"}}'
)


# ── Retrieval helpers ─────────────────────────────────────────────────────────

def _truncate_context(context: str, max_lines: int = 3) -> str:
    lines = context.strip().split("\n")
    return "\n".join(lines[-max_lines:]) if len(lines) > max_lines else context


def _fill_retrieved(retrieved: list, emotion: str, top_k: int = 3) -> list:
    while len(retrieved) < top_k:
        retrieved.append({
            "context": "Speaker: I've been going through something difficult.",
            "gold_response": "That sounds really hard. I'm here to listen.",
            "emotion": emotion,
            "similarity": 0.0,
        })
    return retrieved


def _format_examples(retrieved: list) -> dict[str, str]:
    contexts = []
    responses = []
    for i, example in enumerate(retrieved, 1):
        context = _truncate_context(example["context"])
        response = example["gold_response"]
        contexts.append(f'{i}. Context: {context}\n   Response: "{response}"\n\n')
        responses.append(f'{i}. "{response}"\n')
    return {
        "context_examples": "".join(contexts),
        "response_examples": "".join(responses) + "\n",
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

async def empathy_mas_c(dialogue_context: str, llm, retriever, top_k: int, *,
                        examples=None, planner=True, selector=True) -> dict:
    # Predict the speaker's emotion.
    emotion_data = await llm.generate_json(
        EMOTION_SYSTEM,
        f"Dialogue:\n{dialogue_context}",
        max_tokens=128,
    )
    if isinstance(emotion_data, list):
        emotion_data = emotion_data[0] if emotion_data else {}
    if examples is not None and not emotion_data.get("emotion"):
        raise ValueError("Missing predicted emotion in controlled run")
    emotion = emotion_data.get("emotion", "sad")

    # Retrieve demonstrations locally.
    if examples is None:
        retrieved = retriever.retrieve(dialogue_context, emotion=emotion, top_k=top_k)
        retrieved = _fill_retrieved(retrieved, emotion, top_k=top_k)
    else:
        retrieved = examples(emotion)
    ex = _format_examples(retrieved)

    # Plan the response when planning is enabled.
    if planner:
        plan = await llm.generate_json(
            planner_prompt(PLANNER_SYSTEM, retrieved).format(emotion=emotion, **ex),
            f"Current dialogue:\n{dialogue_context}",
            max_tokens=256,
        )
        if isinstance(plan, list):
            plan = plan[0] if plan else {}

    else:
        plan = {}

    strategy = plan.get("strategy", "emotional_validation")
    tone = plan.get("tone", "warm")
    key_points = ", ".join(plan.get("key_points", ["acknowledge feelings"]))
    avoid = plan.get("avoid", "generic openers")
    generator_kwargs = dict(
        strategy=strategy,
        tone=tone,
        key_points=key_points,
        avoid=avoid,
        **ex,
    )

    def generate_candidate(template):
        return llm.generate(
            generator_prompt(template, retrieved, planner).format(**generator_kwargs),
            f"Dialogue:\n{dialogue_context}",
            temperature=0.1,
            max_tokens=128,
        )

    if selector:
        response_comfort, response_explore = await asyncio.gather(
            generate_candidate(COMFORT_SYSTEM), generate_candidate(EXPLORE_SYSTEM)
        )
        selector_data = await llm.generate_json(
            SELECTOR_SYSTEM.format(
                emotion=emotion,
                response_a=response_comfort,
                response_b=response_explore,
            ),
            f"Dialogue context:\n{dialogue_context}",
            max_tokens=128,
        )
        if isinstance(selector_data, list):
            selector_data = selector_data[0] if selector_data else {}
        if not isinstance(selector_data, dict):
            selector_data = {}

    else:
        response_comfort = await generate_candidate(COMFORT_SYSTEM)
        response_explore = None
        selector_data = {"selected": "A"}

    selected = selector_data.get("selected")
    selected_key = selected.strip().upper() if isinstance(selected, str) else None
    if selected_key not in ("A", "B"):
        selected_key = "A" if response_comfort.strip() else "B"
        refined = None
    else:
        refined = selector_data.get("response")

    base_response = response_comfort if selected_key == "A" else response_explore
    selected_generator = "comfort" if selected_key == "A" else "explore"
    refined = refined.strip() if isinstance(refined, str) else ""
    selected_response = refined or base_response

    return {
        "response": selected_response,
        "emotion": emotion_data,
        "plan": plan,
        "response_comfort": response_comfort,
        "response_explore": response_explore,
        "selector": selector_data,
        "selector_version": SELECTOR_VERSION if selector else None,
        "selector_refined": bool(refined) and refined != base_response.strip(),
        "selected_generator": selected_generator,
        "retrieved_examples": [
            {
                "context_preview": _truncate_context(r["context"], 2),
                "gold_response": r["gold_response"],
                "emotion": r["emotion"],
                "similarity": r.get("similarity", 0),
            }
            for r in retrieved
        ],
        "llm_calls": 2 + int(planner) + 2 * int(selector),
    }
