import os
import requests
import streamlit as st

# ======================================================
# Configuration
# ======================================================
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Emotion → Music Recommender",
    page_icon="🎧",
    layout="wide"
)

# ======================================================
# Custom Music-Themed CSS
# ======================================================
MUSIC_CSS = """
<style>
.stApp {
  background: linear-gradient(135deg, #0f0c29 0%, #302b63 45%, #24243e 100%);
  color: #F2F5F7 !important;
}
.music-card {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 18px;
  padding: 1rem 1.2rem;
  margin-bottom: 0.8rem;
  box-shadow: 0 8px 24px rgba(0,0,0,0.25);
}
.song {
  background: rgba(255,255,255,0.05);
  border-radius: 12px;
  padding: 0.7rem 0.9rem;
  margin-bottom: 0.4rem;
}
.song a {
  color: #9ad0ff;
  text-decoration: none;
}
.song a:hover {
  text-decoration: underline;
}
.stButton>button {
  background: #7c4dff;
  color: white;
  border-radius: 12px;
  border: none;
}
.divider {
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.25), transparent);
  margin: 1rem 0;
}
</style>
"""
st.markdown(MUSIC_CSS, unsafe_allow_html=True)

# ======================================================
# Header
# ======================================================
st.markdown("## 🎧 **Emotion → Music Recommender**")
st.markdown(
    "<div class='music-card'>Detect emotions from face or text "
    "and get mood-matching or mood-uplifting music recommendations.</div>",
    unsafe_allow_html=True
)

st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

# ======================================================
# Session State
# ======================================================
if "last_emotion" not in st.session_state:
    st.session_state.last_emotion = None
if "last_recs" not in st.session_state:
    st.session_state.last_recs = []

# ======================================================
# Helper Functions (API calls)
# ======================================================
def post_text_emotion(text: str):
    r = requests.post(f"{FASTAPI_URL}/predict/text", json={"text": text})
    r.raise_for_status()
    return r.json()["emotion"]

def post_face_emotion(image_bytes: bytes):
    files = {"file": ("face.jpg", image_bytes, "image/jpeg")}
    r = requests.post(f"{FASTAPI_URL}/predict/face-image", files=files)
    r.raise_for_status()
    return r.json()["emotion"]

def post_webcam_emotion():
    r = requests.get(f"{FASTAPI_URL}/predict/face-webcam")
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
    for s in recs:
        st.markdown(
            f"""
            <div class="song">
            🎵 <strong>{s['name']}</strong> — <em>{s['artist']}</em><br>
            <a href="{s['link']}" target="_blank">Open on Spotify</a>
            </div>
            """,
            unsafe_allow_html=True
        )

# ======================================================
# Tabs
# ======================================================
tab_face, tab_webcam, tab_text = st.tabs(
    ["🖼️ Face (Upload / Camera)", "📷 Webcam (Backend)", "💬 Text"]
)

# ------------------------------------------------------
# Face Image (Upload or Camera)
# ------------------------------------------------------
with tab_face:
    st.markdown("### 🖼️ Facial Emotion Detection")
    st.markdown(
        "<div class='music-card'>Upload a face image or use your camera. "
        "Emotion is detected using a CNN trained on FER2013.</div>",
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        uploaded = st.file_uploader("Upload face image", type=["jpg", "png", "jpeg"])
        if uploaded:
            st.image(uploaded, use_column_width=True)

    with col2:
        camera_image = st.camera_input("Or capture from camera")

    uplift = st.toggle("Cheer me up instead of matching my mood 🎶", value=False)

    if st.button("Analyze & Recommend (Face)"):
        try:
            img_bytes = None
            if uploaded:
                img_bytes = uploaded.read()
            elif camera_image:
                img_bytes = camera_image.getvalue()

            if not img_bytes:
                st.warning("Please upload or capture an image.")
            else:
                emo = post_face_emotion(img_bytes)
                st.session_state.last_emotion = emo
                st.success(f"Detected emotion: **{emo}**")

                recs = post_recommendations(emo, uplift)
                st.session_state.last_recs = recs

                st.markdown("### 🎶 Recommended Songs")
                render_recommendations(recs)

        except Exception as e:
            st.error(f"Error: {e}")

# ------------------------------------------------------
# Webcam (Backend)
# ------------------------------------------------------
with tab_webcam:
    st.markdown("### 📷 Backend Webcam Detection")
    st.markdown(
        "<div class='music-card'>Uses backend webcam access "
        "(works only when FastAPI runs locally).</div>",
        unsafe_allow_html=True
    )

    uplift2 = st.toggle("Cheer me up 🎶", key="uplift2", value=False)

    if st.button("Analyze & Recommend (Webcam)"):
        try:
            emo = post_webcam_emotion()
            st.session_state.last_emotion = emo
            st.success(f"Detected emotion: **{emo}**")

            recs = post_recommendations(emo, uplift2)
            st.session_state.last_recs = recs

            st.markdown("### 🎶 Recommended Songs")
            render_recommendations(recs)

        except Exception as e:
            st.error(f"Error: {e}")

# ------------------------------------------------------
# Text Emotion
# ------------------------------------------------------
with tab_text:
    st.markdown("### 💬 Text Emotion Detection")
    st.markdown(
        "<div class='music-card'>Emotion is detected using a BERT-based "
        "text emotion classifier mapped to FER2013 classes.</div>",
        unsafe_allow_html=True
    )

    text = st.text_area("Describe how you feel:", "I feel relaxed and calm today")
    uplift3 = st.toggle("Cheer me up 🎶", key="uplift3", value=False)

    if st.button("Analyze & Recommend (Text)"):
        try:
            emo = post_text_emotion(text)
            st.session_state.last_emotion = emo
            st.success(f"Detected emotion: **{emo}**")

            recs = post_recommendations(emo, uplift3)
            st.session_state.last_recs = recs

            st.markdown("### 🎶 Recommended Songs")
            render_recommendations(recs)

        except Exception as e:
            st.error(f"Error: {e}")

# ======================================================
# Footer
# ======================================================
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
with st.expander("Last detected emotion & recommendations"):
    st.write("**Last emotion:**", st.session_state.last_emotion)
    render_recommendations(st.session_state.last_recs)
