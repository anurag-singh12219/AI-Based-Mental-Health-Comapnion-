# ===========================
# 1. IMPORTS
# ===========================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, models

print("TensorFlow version:", tf.__version__)

# ===========================
# 2. LOAD CSV FILE
# ===========================
# Make sure IMDB Dataset.csv is in the same directory as this notebook.
# If it's in another folder, give full path like: "data/IMDB Dataset.csv"
df = pd.read_csv("IMDB Dataset.csv")

print("Columns in CSV:", df.columns)
print("First 5 rows:")
print(df.head())

# Expected columns: "review" and "sentiment" (positive/negative)
# If your column names are different, change them here:
text_column = "review"
label_column = "sentiment"

# ===========================
# 3. CONVERT SENTIMENT TO NUMERIC LABEL
# ===========================
# Map "positive" -> 1, "negative" -> 0
df["label"] = df[label_column].map({"negative": 0, "positive": 1})

# Drop any rows with missing values just in case
df = df.dropna(subset=[text_column, "label"]).reset_index(drop=True)

print("\nLabel counts:")
print(df["label"].value_counts())

# ===========================
# 4. TRAIN / VALIDATION SPLIT
# ===========================
X = df[text_column].values
y = df["label"].values

train_texts, val_texts, train_labels, val_labels = train_test_split(
    X,
    y,
    test_size=0.2,          # 80% train, 20% validation
    random_state=42,
    stratify=y              # keep class balance
)

print("\nTrain size:", len(train_texts))
print("Val size:", len(val_texts))

# ===========================
# 5. TOKENIZATION & PADDING
# ===========================
vocab_size = 20000   # use top 20k words
max_length = 200     # max tokens per review
oov_token = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
tokenizer.fit_on_texts(train_texts)

# Convert texts to sequences (list of integers)
X_train_seq = tokenizer.texts_to_sequences(train_texts)
X_val_seq   = tokenizer.texts_to_sequences(val_texts)

# Pad sequences to same length
X_train = pad_sequences(X_train_seq, maxlen=max_length, padding="post", truncating="post")
X_val   = pad_sequences(X_val_seq,   maxlen=max_length, padding="post", truncating="post")

y_train = np.array(train_labels)
y_val   = np.array(val_labels)

print("\nX_train shape:", X_train.shape)
print("X_val shape:", X_val.shape)

# ===========================
# 6. BUILD TENSORFLOW MODEL
# ===========================
embedding_dim = 64

model = models.Sequential([
    layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length),
    layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
    layers.Bidirectional(layers.LSTM(32)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")   # output: probability between 0 and 1
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# ===========================
# 7. TRAIN THE MODEL
# ===========================
epochs = 3
batch_size = 128

history = model.fit(
    X_train,
    y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(X_val, y_val)
)

# ===========================
# 8. EVALUATE ON VALIDATION SET
# ===========================
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\nValidation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

# ===========================
# 9. PREDICTION FUNCTION
# ===========================
def predict_sentiment(review_text):
    """
    Predict sentiment for one review string.
    Returns label + score.
    """
    seq = tokenizer.texts_to_sequences([review_text])
    padded = pad_sequences(seq, maxlen=max_length, padding="post", truncating="post")
    prob = model.predict(padded, verbose=0)[0][0]

    if prob >= 0.5:
        label = "Positive 😀"
    else:
        label = "Negative 😞"

    return label, float(prob)

# ===========================
# 10. TEST WITH EXAMPLES
# ===========================
test_reviews = [
    "This movie was absolutely fantastic, I loved every part of it!",
    "Worst movie I have ever seen, total waste of time.",
    "It was okay, not the best but not the worst either."
]

print("\nSample predictions:")
for r in test_reviews:
    label, score = predict_sentiment(r)
    print(f"Review: {r}")
    print(f"Prediction: {label} (score={score:.3f})\n")
