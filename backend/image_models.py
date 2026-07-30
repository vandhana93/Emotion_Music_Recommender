import cv2
import numpy as np
from tensorflow.keras.models import load_model # type: ignore
from collections import Counter
import os

# --------------------------------
# Load model ONCE (best practice)
# --------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "vgg16+transformer.keras")

model = load_model(MODEL_PATH)

# Emotion labels (FER2013 AFTER merging Disgust → Angry)
emotion_labels = ['angry', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Haar Cascade face detector
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------------------------------------------------
# Predict emotion from a SINGLE IMAGE (file upload)
# -------------------------------------------------
def detect_emotion_from_image(img_path: str) -> str:
    image = cv2.imread(img_path)

    if image is None:
        return "Invalid Image"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_crop = gray[y:y+h, x:x+w]

        # Resize to FER2013 input size
        face_resized = cv2.resize(face_crop, (48, 48))

        # Preprocess for CNN
        face_input = face_resized / 255.0
        face_input = np.reshape(face_input, (1, 48, 48, 1))

        pred = model.predict(face_input, verbose=0)
        return emotion_labels[np.argmax(pred)]

    return "No Face Detected"


# -------------------------------------------------
# Predict emotion from WEBCAM (majority voting)
# -------------------------------------------------
def detect_emotion_from_webcam() -> str:
    cap = cv2.VideoCapture(0)
    emotions_detected = []
    total_frames = 20
    frame_count = 0

    while frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            face_crop = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_crop, (48, 48))

            face_input = face_resized / 255.0
            face_input = np.reshape(face_input, (1, 48, 48, 1))

            pred = model.predict(face_input, verbose=0)
            emotions_detected.append(
                emotion_labels[np.argmax(pred)]
            )

        frame_count += 1

    cap.release()

    if emotions_detected:
        return Counter(emotions_detected).most_common(1)[0][0]

    return "No Face Detected"
