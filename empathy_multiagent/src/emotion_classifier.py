# src/emotion_classifier.py
# Load the DistilBERT emotion classifier once.
# Model: bdotloh/distilbert-base-uncased-empathetic-dialogues-context
# Predict one of 32 EmpatheticDialogues labels.

_classifier = None


def get_classifier():
    global _classifier
    if _classifier is not None:
        return _classifier

    from transformers import pipeline
    print("Loading DistilBERT emotion classifier "
          "(bdotloh/distilbert-base-uncased-empathetic-dialogues-context)...")
    _classifier = pipeline(
        "text-classification",
        model="bdotloh/distilbert-base-uncased-empathetic-dialogues-context",
        top_k=3,
    )
    print("Emotion classifier loaded.")
    return _classifier


def _extract_last_speaker_utterance(dialogue_context: str) -> str:
    """Extract the last speaker turn from the dialogue."""
    lines = dialogue_context.strip().split("\n")
    for line in reversed(lines):
        if line.strip().lower().startswith("speaker:"):
            return line.split(":", 1)[1].strip()
    # Fall back to the last nonempty line.
    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return dialogue_context


def classify_emotion(dialogue_context: str) -> dict:
    """Classify the last speaker turn and return its label, confidence, top three predictions and input text."""
    clf = get_classifier()
    text = _extract_last_speaker_utterance(dialogue_context)

    raw = clf(text)  # list of dicts [{"label": ..., "score": ...}, ...]
    # With top_k and a string input, the pipeline returns a list of dictionaries.
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]

    top3 = [(r["label"].lower().strip(), float(r["score"])) for r in raw]

    return {
        "emotion": top3[0][0],
        "confidence": top3[0][1],
        "top3": top3,
        "input_text": text,
    }
