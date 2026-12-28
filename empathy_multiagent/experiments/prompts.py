"""Remove only instructions whose inputs are absent in the ablation."""


def planner_prompt(template, examples):
    if not examples:
        template = template.replace(
            "EXAMPLES OF GOOD EMPATHETIC RESPONSES IN SIMILAR SITUATIONS:\n{context_examples}",
            "",
        ).replace("brief note on style inspired by examples", "brief note on style")
    return template


def generator_prompt(template, examples, plan):
    if not examples:
        template = template.replace(
            "REFERENCE EXAMPLES (match their style AND LENGTH):\n{response_examples}",
            "",
        ).replace(
            "The reference examples above are typically 8-15 words. Match their length. ",
            "",
        )
    if not plan:
        template = template.replace(
            "PLAN: Strategy: {strategy}, Tone: {tone}\nPoints: {key_points}. Avoid: {avoid}\n\n",
            "",
        )
    return template
