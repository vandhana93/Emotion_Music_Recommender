import pandas as pd
import os
import random

# ======================================================
# 1️⃣ Load Dataset safely
# ======================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Music Info.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Please place 'Music Info.csv' in data/ folder."
    )

music_df = pd.read_csv(DATA_PATH)

# Remove rows with missing valence / energy
music_df = music_df.dropna(subset=["valence", "energy", "spotify_id"])

# ======================================================
# 2️⃣ Create Spotify Track URL
# ======================================================
def track_id_to_spotify_url(track_id: str) -> str:
    return f"https://open.spotify.com/track/{track_id}"

music_df["spotify_url"] = music_df["spotify_id"].apply(track_id_to_spotify_url)

# ======================================================
# 3️⃣ Emotion-Based Music Recommendation
# ======================================================
def recommend_songs_by_emotion(
    emotion: str,
    n: int = 5,
    uplift: bool = False
):
    """
    Recommend songs based on emotion.

    Parameters:
    - emotion : detected emotion (FER2013 based)
    - n       : number of songs
    - uplift  :
        False → mood-matching
        True  → mood-uplifting
    """

    emotion = emotion.lower().strip()

    # ==================================================
    # 🎧 Mood-Matching Mode
    # ==================================================
    if not uplift:

        if emotion == "sad":
            recs = music_df[
                (music_df["valence"] < 0.4) &
                (music_df["energy"] < 0.5)
            ]

        elif emotion == "happy":
            recs = music_df[
                (music_df["valence"] > 0.6) &
                (music_df["energy"] > 0.5)
            ]

        elif emotion == "angry":
            recs = music_df[
                (music_df["valence"] < 0.4) &
                (music_df["energy"] > 0.7)
            ]

        elif emotion == "fear":
            recs = music_df[
                (music_df["valence"] < 0.4) &
                (music_df["energy"].between(0.5, 0.8))
            ]

        elif emotion == "surprise":
            recs = music_df[
                (music_df["valence"].between(0.4, 0.7)) &
                (music_df["energy"] > 0.6)
            ]

        else:  # neutral
            recs = music_df[
                (music_df["valence"].between(0.4, 0.6)) &
                (music_df["energy"].between(0.4, 0.6))
            ]

    # ==================================================
    # 🌈 Mood-Uplifting Mode
    # ==================================================
    else:

        if emotion == "sad":
            recs = music_df[
                (music_df["valence"] > 0.6) &
                (music_df["energy"].between(0.4, 0.7))
            ]

        elif emotion == "angry":
            recs = music_df[
                (music_df["valence"] > 0.5) &
                (music_df["energy"] < 0.5)
            ]

        elif emotion == "fear":
            recs = music_df[
                (music_df["valence"] > 0.6) &
                (music_df["energy"].between(0.3, 0.6))
            ]

        elif emotion == "happy":
            recs = music_df[
                (music_df["valence"] > 0.6) &
                (music_df["energy"] > 0.5)
            ]

        elif emotion == "surprise":
            recs = music_df[
                (music_df["valence"].between(0.5, 0.8)) &
                (music_df["energy"] > 0.6)
            ]

        else:  # neutral
            recs = music_df[
                (music_df["valence"].between(0.4, 0.6)) &
                (music_df["energy"].between(0.4, 0.6))
            ]

    # ==================================================
    # 🔁 Fallback if no results
    # ==================================================
    if recs.empty:
        recs = music_df.sample(n)

    # Random selection
    recs_sampled = recs.sample(min(n, len(recs)))

    # ==================================================
    # ✅ Streamlit / FastAPI friendly output
    # ==================================================
    results = [
        {
            "name": row["name"],
            "artist": row["artist"],
            "link": row["spotify_url"]
        }
        for _, row in recs_sampled.iterrows()
    ]

    return results
