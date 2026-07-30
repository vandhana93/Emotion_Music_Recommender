import os
import requests
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# =====================================================
# Configuration
# =====================================================
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Emotion → Music Recommender",
    page_icon="🎧",
    layout="wide"
)

# =====================================================
# Styling
# =====================================================
APP_CSS = """
<style>
.stApp {
  background: linear-gradient(135deg, #0d0b28, #2c247d, #0e0a3c);
  color: #E9E9EF !important;
}
header, footer {visibility: hidden;}

.title-card {
  background: rgba(255,255,255,0.08);
  border-radius: 20px;
  padding: 1.4rem;
  text-align: center;
  margin-bottom: 1rem;
}

.music-card {
  background: rgba(255,255,255,0.06);
  border-radius: 16px;
  padding: 1rem 1.2rem;
}

.song {
  background: rgba(255,255,255,0.08);
  border-radius: 14px;
  padding: 0.7rem 1rem;
  margin-bottom: 0.5rem;
}

a.song-link {
  color: #9ad0ff !important;
  text-decoration: none;
}
a.song-link:hover {
  text-decoration: underline;
}

.stButton>button {
  background: linear-gradient(135deg, #6e3cf7, #8b68fc);
  color: white;
  border-radius: 12px;
  border: none;
}

.divider {
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
  margin: 1rem 0;
}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

# =====================================================
# Header
# =====================================================
st.markdown(
    """
    <div class="title-card">
        <h1>🎧 Emotion → Music Recommender</h1>
        <p>FER2013 Emotion Detection + Spotify Valence–Energy Music Recommendation</p>
    </div>
    """,
    unsafe_allow_html=True
)

# =====================================================
# Session State
# =====================================================
if "last_emotion" not in st.session_state:
    st.session_state.last_emotion = None
if "last_recs" not in st.session_state:
    st.session_state.last_recs = []

# =====================================================
# API Helper Functions
# =====================================================
def post_text_emotion(text: str):
    r = requests.post(f"{FASTAPI_URL}/predict/text", json={"text": text})
    r.raise_for_status()
    return r.json()["emotion"]

def post_face_emotion(image_bytes: bytes):
    files = {"file": ("face.jpg", image_bytes, "image/jpeg")}
    r = requests.post(f"{FASTAPI_URL}/predict/face-image", files=files)
    r.raise_for_status()
    return r.json()["emotion"]

def post_recommendations(emotion: str, uplift: bool):
    r = requests.post(
        f"{FASTAPI_URL}/recommend",
        json={"emotion": emotion, "uplift": uplift}
    )
    r.raise_for_status()
    return r.json()["recommendations"]

def render_recommendations(recs):
    if not recs:
        st.info("No recommendations available.")
        return
    for s in recs:
        st.markdown(
            f"""
            <div class="song">
                🎵 <strong>{s['name']}</strong> — <em>{s['artist']}</em><br>
                <a class="song-link" href="{s['link']}" target="_blank">Open on Spotify</a>
            </div>
            """,
            unsafe_allow_html=True
        )

# =====================================================
# Tabs
# =====================================================
tab_face, tab_text, tab_logic = st.tabs([
    "🖼️ Face",
    "💬 Text",
    "📊 Recommender Logic"
])

# =====================================================
# 📊 Logic Tab
# =====================================================
with tab_logic:
    st.markdown("## 🎼 How Music is Recommended")

    st.markdown(
        """
        <div class="music-card">
        The recommender uses a <strong>Valence–Energy</strong> model:
        <ul>
            <li><b>Valence</b>: how positive or pleasant a song feels</li>
            <li><b>Energy</b>: how intense or active a song is</li>
        </ul>
        Songs are selected to either:
        <ul>
            <li>🎯 Match your current mood</li>
            <li>🌤️ Gently uplift your mood</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

    df = pd.DataFrame({
        "Emotion": ["Angry", "Fear", "Sad", "Happy", "Surprise", "Neutral"],
        "Valence": ["Low", "Low", "Low", "High", "Medium", "Medium"],
        "Energy": ["High", "Medium", "Low", "High", "High", "Medium"]
    })
    st.dataframe(df, hide_index=True, width="stretch")

# =====================================================
# 🖼️ Face Tab
# =====================================================
with tab_face:
    st.markdown("### 🖼️ Facial Emotion Detection")
    st.markdown(
        "<div class='music-card'>Upload a face image or use your camera.</div>",
        unsafe_allow_html=True
    )

    mode = st.radio("Input Mode", ["Upload Image", "Use Camera"], horizontal=True)
    image_bytes = None

    if mode == "Upload Image":
        uploaded = st.file_uploader("Upload face image", type=["jpg", "jpeg", "png"])
        if uploaded:
            st.image(uploaded, use_container_width=True)
            image_bytes = uploaded.read()
    else:
        cam = st.camera_input("Capture face")
        if cam:
            st.image(cam, use_container_width=True)
            image_bytes = cam.getvalue()

    uplift = st.toggle("🎶 Cheer me up instead of matching my mood", value=False)

    if st.button("Analyze & Recommend (Face)"):
        if not image_bytes:
            st.warning("Please provide an image.")
        else:
            emo = post_face_emotion(image_bytes)
            st.session_state.last_emotion = emo
            st.success(f"Detected Emotion: **{emo}**")

            recs = post_recommendations(emo, uplift)
            st.session_state.last_recs = recs
            render_recommendations(recs)

# =====================================================
# 💬 Text Tab
# =====================================================
with tab_text:
    st.markdown("### 💬 Text Emotion Detection")
    st.markdown(
        "<div class='music-card'>Emotion detected using a BERT-based model.</div>",
        unsafe_allow_html=True
    )

    user_text = st.text_area(
        "How are you feeling today?",
        "I feel calm and relaxed."
    )
    uplift2 = st.toggle("🎶 Cheer me up instead of matching my mood", value=False)

    if st.button("Analyze & Recommend (Text)"):
        emo = post_text_emotion(user_text)
        st.session_state.last_emotion = emo
        st.success(f"Detected Emotion: **{emo}**")

        recs = post_recommendations(emo, uplift2)
        st.session_state.last_recs = recs
        render_recommendations(recs)

# =====================================================
# Footer
# =====================================================
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
with st.expander("🕒 Last Detected Emotion & Playlist"):
    st.write("Emotion:", st.session_state.last_emotion)
    render_recommendations(st.session_state.last_recs)

