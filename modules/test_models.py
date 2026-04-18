import os
import numpy as np
import tensorflow as tf
import keras
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "modules", "models")

speech_path = os.path.join(MODEL_DIR, "speech_emotion_model.h5")
# face_path   = os.path.join(MODEL_DIR, "face_emotion_model.h5")

print("TF/Keras versions:")
import tensorflow as tf
print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)

print("\nLoading speech model...")
speech_model = load_model(speech_path, compile=False, safe_mode=False)
print("Speech model loaded.")

# print("\nLoading face model...")
# face_model = load_model(face_path, compile=False, safe_mode=False)
# print("Face model loaded.")

# Dummy shapes – just to verify forward pass
dummy_audio = np.random.rand(1, 40, 200, 1).astype("float32")
# dummy_face  = np.random.rand(1, 48, 48, 3).astype("float32")

print("\nTesting dummy predictions...")
print("Speech logits:", speech_model.predict(dummy_audio))
# print("Face logits:", face_model.predict(dummy_face))
