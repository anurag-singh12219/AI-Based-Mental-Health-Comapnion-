# modules/face_inference.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from deepface import DeepFace

USE_DEEPFACE = True

if not USE_DEEPFACE:
    model = load_model("models/face_emotion_model.h5")

def predict_face_emotion(image):  # image: BGR frame
    if USE_DEEPFACE:
        result = DeepFace.analyze(img_path = image, actions=['emotion'])
        return result['emotion'], result['emotion_score'] # or result['emotion']
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (48,48)).reshape(1,48,48,1)/255.0
        preds = model.predict(face)[0]
        idx = preds.argmax()
        labels = ['angry','disgust','fear','happy','sad','surprise','neutral']
        return labels[idx], float(preds[idx])
