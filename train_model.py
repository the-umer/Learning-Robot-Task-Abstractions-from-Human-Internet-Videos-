import sys
import os

# 🔥 Add FULL src path explicitly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from feature_extraction import process_frames

# ---------------- LOAD ANNOTATIONS ----------------
df = pd.read_csv("annotations/annotations.csv")

# ---------------- EXTRACT FEATURES ----------------
features = process_frames("data/frames")

# convert to dict
feature_dict = {f: kp for f, kp in features}

X = []
y = []

for _, row in df.iterrows():
    frame = row["frame"]
    action = row["action"]

    if frame in feature_dict:
        X.append(feature_dict[frame])
        y.append(action)

X = np.array(X)
y = np.array(y)

print("Feature shape:", X.shape)

# ---------------- ENCODE LABELS ----------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# save label classes (IMPORTANT for inference later)
os.makedirs("models", exist_ok=True)
np.save("models/labels.npy", le.classes_)

# ---------------- CREATE SEQUENCES ----------------
def create_sequences(X, y, seq_length=10):
    X_seq, y_seq = [], []

    for i in range(len(X) - seq_length):
        X_seq.append(X[i:i+seq_length])
        y_seq.append(y[i+seq_length])

    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X, y_encoded)

print("Sequence shape:", X_seq.shape)

# ---------------- BUILD MODEL ----------------
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, return_sequences=True, input_shape=(X_seq.shape[1], X_seq.shape[2])),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(len(set(y_encoded)), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------- TRAIN MODEL ----------------
model.fit(X_seq, y_seq, epochs=20, batch_size=16)

# ---------------- SAVE MODEL ----------------
model.save("models/action_model.keras")

print("✅ Model saved successfully!")