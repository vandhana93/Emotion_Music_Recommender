from transformers import pipeline  # type: ignore

# ======================================================
# 1️⃣ Emotion Mapping (Text → FER2013 emotions)
# ======================================================
EMOTION_MAPPING = {
    # Positive emotions
    "joy": "happy",
    "love": "happy",
    "excitement": "happy",
    "amusement": "happy",

    # Neutral emotions
    "interest": "neutral",
    "calmness": "neutral",
    "satisfaction": "neutral",

    # Negative emotions
    "sadness": "sad",
    "anger": "angry",
    "disgust": "angry",   # merged into angry
    "fear": "fear",

    # Surprise
    "surprise": "surprise"
}

# ======================================================
# 2️⃣ Lazy-loaded Text Emotion Model (IMPORTANT)
# ======================================================
_text_classifier = None  # model NOT loaded at startup

def get_text_model():
    """
    Load the BERT emotion classifier only when needed.
    Prevents FastAPI startup crash.
    """
    global _text_classifier
    if _text_classifier is None:
        _text_classifier = pipeline(
            "text-classification",
            model="ayoubkirouane/BERT-Emotions-Classifier",
            return_all_scores=True
        )
    return _text_classifier


# ======================================================
# 3️⃣ Predict Emotion from Text
# ======================================================
def detect_emotion_from_text(text: str) -> str:
    """
    Detect emotion from text input and map it
    to FER2013 emotion labels.
    """

    if not text or not text.strip():
        return "neutral"

    classifier = get_text_model()
    predictions = classifier(text)[0]

    # Get highest confidence emotion
    top_emotion = max(predictions, key=lambda x: x["score"])["label"].lower()

    # Map to FER2013 emotion
    return EMOTION_MAPPING.get(top_emotion, "neutral")
