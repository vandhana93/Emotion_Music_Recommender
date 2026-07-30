from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import Optional
import tempfile
import os

# ---------------------------------------------------
# Import local project modules (YOUR versions)
# ---------------------------------------------------
from backend.image_models import (
    detect_emotion_from_image,
    detect_emotion_from_webcam
)
from backend.text_models import detect_emotion_from_text
from backend.music_recommender import recommend_songs_by_emotion

# ---------------------------------------------------
# FastAPI App
# ---------------------------------------------------
app = FastAPI(
    title="Emotion-Based Music Recommender API",
    version="1.0"
)

# ---------------------------------------------------
# 🧾 Pydantic Models
# ---------------------------------------------------
class TextInput(BaseModel):
    text: str

class MusicInput(BaseModel):
    emotion: str
    uplift: Optional[bool] = False
    n: Optional[int] = 5

# ---------------------------------------------------
# 🧠 Text Emotion Detection (BERT)
# ---------------------------------------------------
@app.post("/predict/text")
async def predict_text_emotion(input_data: TextInput):
    """
    Detect emotion from text using a BERT-based model
    and map it to FER2013 emotion labels.
    """
    try:
        emotion = detect_emotion_from_text(input_data.text)
        return {
            "emotion": emotion
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Text emotion prediction failed: {str(e)}"
        )

# ---------------------------------------------------
# 🖼️ Face Emotion Detection (Uploaded Image)
# ---------------------------------------------------
@app.post("/predict/face-image")
async def predict_face_from_image(file: UploadFile = File(...)):
    """
    Detect facial emotion from an uploaded image
    using CNN trained on FER2013.
    """
    try:
        # Save uploaded image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(await file.read())
            img_path = tmp.name

        emotion = detect_emotion_from_image(img_path)

        # Cleanup
        os.remove(img_path)

        return {
            "emotion": emotion
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Face image prediction failed: {str(e)}"
        )

# ---------------------------------------------------
# 🎥 Face Emotion Detection (Webcam - Local Only)
# ---------------------------------------------------
@app.get("/predict/face-webcam")
def predict_face_from_webcam():
    """
    Detect emotion from webcam using majority voting.
    (Works only when running locally)
    """
    try:
        emotion = detect_emotion_from_webcam()
        return {
            "emotion": emotion
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Webcam emotion prediction failed: {str(e)}"
        )

# ---------------------------------------------------
# 🎵 Music Recommendation Endpoint
# ---------------------------------------------------
@app.post("/recommend")
async def recommend_music(input_data: MusicInput):
    """
    Recommend songs based on detected emotion.
    Supports:
    - mood-matching
    - mood-uplifting
    """
    try:
        songs = recommend_songs_by_emotion(
            emotion=input_data.emotion,
            uplift=input_data.uplift,
            n=input_data.n
        )

        return {
            "emotion": input_data.emotion,
            "uplift": input_data.uplift,
            "recommendations": songs
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Music recommendation failed: {str(e)}"
        )

# ---------------------------------------------------
# 🏠 Root Endpoint
# ---------------------------------------------------
@app.get("/")
def home():
    return {
        "message": "Welcome to the Emotion-Based Music Recommender API 🎵",
        "emotion_classes": [
            "angry",
            "fear",
            "happy",
            "sad",
            "surprise",
            "neutral"
        ],
        "available_endpoints": {
            "/predict/text": "POST - Detect emotion from text",
            "/predict/face-image": "POST - Detect emotion from uploaded image",
            "/predict/face-webcam": "GET - Detect emotion from webcam (local)",
            "/recommend": "POST - Get music recommendations"
        }
    }
