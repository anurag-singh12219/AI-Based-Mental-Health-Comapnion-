# modules/face_preprocess.py
import cv2
import os
from tqdm import tqdm

INPUT_DIR = "data/face/raw"
OUT_DIR = "data/face/processed"
os.makedirs(OUT_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def preprocess_image(in_path, out_path, size=(48,48)):
    img = cv2.imread(in_path)
    if img is None:
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces) == 0:
        # fallback: resize whole image
        face = cv2.resize(gray, size)
    else:
        x,y,w,h = faces[0]
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, size)
    cv2.imwrite(out_path, face)

for root, dirs, files in os.walk(INPUT_DIR):
    for f in files:
        if f.lower().endswith(('.jpg','.png','.png','jpeg')):
            in_path = os.path.join(root, f)
            out_path = os.path.join(OUT_DIR, f)
            preprocess_image(in_path, out_path)
