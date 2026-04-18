import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np

FACE_MODEL_PATH = r"modules\models\face_emotion_model_best.keras"  # adjust according to your folder

face_model = load_model(FACE_MODEL_PATH, compile=False)

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']  # same order as class_indices

def predict_face_emotion(face_img_48x48):
    """
    face_img_48x48: np.array of shape (48, 48) grayscale
    """
    img = face_img_48x48.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)   # (48,48,1)
    img = np.expand_dims(img, axis=0)    # (1,48,48,1)
    preds = face_model.predict(img)
    idx = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0]))
    return EMOTION_LABELS[idx], confidence
