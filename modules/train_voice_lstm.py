# Updated Colab Code for >95% Accuracy

import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import zipfile

print("Starting training script...")

# Step 1: Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')
print("Google Drive mounted.")

# Step 2: Unzip Dataset
# zip_path = '/content/drive/MyDrive/AI_Mental_Health_Companion/voice_model/Audio_Speech_Actors_01-24.zip'
# extract_path = '/content/drive/MyDrive/AI_Mental_Health_Companion/voice_model/ravdess/'
# try:
#     with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#         zip_ref.extractall(extract_path)
#     print("Dataset unzipped successfully.")
# except Exception as e:
#     print(f"Error unzipping: {e}")
#     raise

# Step 3: Define Paths and Labels
data_path = extract_path
emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
emotion_map = {'01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad', '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'}

# Step 4: Function to Extract MFCC Features
def extract_features(file_path, sr=16000, n_mfcc=40, max_len=200):
    try:
        audio, _ = librosa.load(file_path, sr=sr)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)
        if mfcc.shape[1] < max_len:
            mfcc = np.pad(mfcc, ((0, 0), (0, max_len - mfcc.shape[1])), mode='constant')
        else:
            mfcc = mfcc[:, :max_len]
        return mfcc
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

# Step 5: Load Full Data
print("Loading full data...")
X, y = [], []
for actor in sorted(os.listdir(data_path)):
    actor_path = os.path.join(data_path, actor)
    if os.path.isdir(actor_path):
        print(f"Processing actor: {actor}")
        for file in os.listdir(actor_path):
            if file.endswith('.wav'):
                parts = file.split('-')
                if len(parts) > 2:
                    emotion_code = parts[2]
                    if emotion_code in emotion_map:
                        emotion = emotion_map[emotion_code]
                        file_path = os.path.join(actor_path, file)
                        features = extract_features(file_path)
                        if features is not None:
                            X.append(features)
                            y.append(emotion)

X = np.array(X)
y = np.array(y)
print(f"Loaded {len(X)} samples.")

# Encode Labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded, num_classes=8)

# Step 6: Stronger Data Augmentation
print("Augmenting data...")
def augment_audio(mfcc):
    augmented = []
    augmented.append(mfcc)  # Original
    augmented.append(mfcc + np.random.randn(*mfcc.shape) * 0.01)  # Noise
    augmented.append(np.roll(mfcc, shift=np.random.randint(-20, 20), axis=1))  # Pitch
    augmented.append(mfcc * np.random.uniform(0.8, 1.2))  # Volume
    return augmented

X_aug, y_aug = [], []
for i in range(len(X)):
    aug_features = augment_audio(X[i])
    for feat in aug_features:
        X_aug.append(feat)
        y_aug.append(y_categorical[i])

X_aug = np.array(X_aug)
y_aug = np.array(y_aug)
X_aug = X_aug[..., np.newaxis]
print(f"Augmented to {len(X_aug)} samples.")

# Step 7: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_aug, y_aug, test_size=0.2, random_state=42, stratify=y_aug.argmax(axis=1))

# Step 8: Class Weights
class_weights = compute_class_weight('balanced', classes=np.unique(y_aug.argmax(axis=1)), y=y_aug.argmax(axis=1))
class_weights = dict(enumerate(class_weights))

# Step 9: Build Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(40, 200, 1)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.3),
    
    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.3),
    
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.3),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(8, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Step 10: Train
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

early_stop = EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True)
checkpoint = ModelCheckpoint('/content/drive/MyDrive/AI_Mental_Health_Companion/voice_model/speech_emotion_model.keras', monitor='val_accuracy', save_best_only=True)
lr_scheduler = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=10, min_lr=1e-6)

print("Training started...")
history = model.fit(
    X_train, y_train,
    epochs=200,  # Increased for higher accuracy
    batch_size=32,
    validation_data=(X_test, y_test),
    class_weight=class_weights,
    callbacks=[early_stop, checkpoint, lr_scheduler],
    shuffle=True
)
print("Training completed.")

# Step 11: Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Step 12: Save
model.save('/content/drive/MyDrive/AI_Mental_Health_Companion/voice_model/speech_emotion_model.keras')
from google.colab import files
files.download('/content/drive/MyDrive/AI_Mental_Health_Companion/voice_model/speech_emotion_model.keras')
print("Model saved.")