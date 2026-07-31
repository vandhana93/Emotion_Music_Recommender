# 🎧 Emotion Music Recommender

An AI-powered Emotion Music Recommender that detects a user's emotions from **facial expressions** or **text** and recommends personalized Spotify songs based on the detected mood.

The project combines **Computer Vision**, **Natural Language Processing (NLP)**, and **Music Recommendation** to deliver a personalized listening experience.

---

## 📌 Features

- 😊 Emotion Detection from Facial Images
- 💬 Emotion Detection from Text using BERT
- 📷 Webcam-based Emotion Detection
- 🎵 Mood-Matching Music Recommendation
- 🌈 Mood-Uplifting Recommendation Mode
- 🎼 Spotify Song Recommendations
- ⚡ FastAPI Backend
- 🎨 Interactive Streamlit Frontend

---

## 🏗️ Project Architecture

```
                  User
                    │
         ┌──────────┴──────────┐
         │                     │
     Face Image             Text Input
         │                     │
         ▼                     ▼
   CNN (VGG16 + Transformer)   BERT
         │                     │
         └──────────┬──────────┘
                    ▼
          Emotion Prediction
                    │
                    ▼
     Music Recommendation Engine
          (Valence + Energy)
                    │
                    ▼
          Spotify Song Suggestions
```

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Deep Learning
- TensorFlow
- Keras
- VGG16
- Transformer

### NLP
- Hugging Face Transformers
- BERT Emotion Classifier

### Computer Vision
- OpenCV
- Haar Cascade Classifier

### Backend
- FastAPI
- Uvicorn

### Frontend
- Streamlit

### Data Processing
- Pandas
- NumPy

### Machine Learning
- Scikit-learn

---

## 📊 Dataset

### FER2013 Dataset
Used for training the facial emotion recognition model.

Detected emotions:
- Angry
- Fear
- Happy
- Sad
- Surprise
- Neutral

---

### Music Dataset

Each song contains attributes such as:

- Artist
- Song Name
- Valence
- Energy
- Spotify ID

These features are used to recommend songs based on emotional state.

---

## 🎯 Emotion Mapping

| Emotion | Recommendation Style |
|----------|----------------------|
| 😀 Happy | Energetic Happy Songs |
| 😢 Sad | Calm Songs / Uplifting Songs |
| 😡 Angry | High Energy / Relaxing Songs |
| 😨 Fear | Soft Relaxing Songs |
| 😲 Surprise | Exciting Songs |
| 😐 Neutral | Balanced Songs |

---

## 📈 Model Performance

| Model | Purpose |
|--------|----------|
| VGG16 + Transformer | Facial Emotion Detection |
| BERT | Text Emotion Detection |

---

## 🔮 Future Enhancements

- 🎤 Voice Emotion Recognition
- 🎧 Spotify API Integration
- ❤️ Personalized Playlist Generation
- ☁️ Cloud Deployment
- 📱 Mobile Application
- 🌍 Multi-language Emotion Detection
- 📊 User Listening History

u found this project useful, please consider giving it a ⭐ on GitHub.
