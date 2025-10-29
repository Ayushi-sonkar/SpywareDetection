import pandas as pd
import joblib
import tensorflow as tf
import os

# Paths
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(BASE, "outputs")
DATA_PATH = os.path.join(OUT, "merged.csv")   # you can change to another dataset

# Load preprocessing + models
scaler = joblib.load(os.path.join(OUT, "scaler.pkl"))
feature_encoders = joblib.load(os.path.join(OUT, "label_encoders.pkl"))
label_encoder_y = joblib.load(os.path.join(OUT, "label_encoder_y.pkl"))

rf = joblib.load(os.path.join(OUT, "rf_model.pkl"))
dnn = tf.keras.models.load_model(os.path.join(OUT, "dnn_model.h5"))

# Load some rows for testing
df = pd.read_csv(DATA_PATH).sample(n=10, random_state=42)  # sample 10 rows
X = df.drop(columns=["label", "source"], errors="ignore")
y_true = df["label"]

# Encode categorical features
for col, le in feature_encoders.items():
    if col in X.columns:
        X[col] = le.transform(X[col].astype(str))

# Scale features
X_scaled = scaler.transform(X)

# -------------------------
# Random Forest Prediction
# -------------------------
rf_pred = rf.predict(X_scaled)
rf_pred_labels = label_encoder_y.inverse_transform(rf_pred)

# -------------------------
# Deep Neural Network Prediction
# -------------------------
dnn_pred = dnn.predict(X_scaled)
dnn_pred_classes = dnn_pred.argmax(axis=1)
dnn_pred_labels = label_encoder_y.inverse_transform(dnn_pred_classes)

# -------------------------
# Results
# -------------------------
print("\n=== Random Forest Predictions ===")
for i in range(len(rf_pred_labels)):
    print(f"True: {y_true.iloc[i]}  |  Predicted: {rf_pred_labels[i]}")

print("\n=== Deep Neural Network Predictions ===")
for i in range(len(dnn_pred_labels)):
    print(f"True: {y_true.iloc[i]}  |  Predicted: {dnn_pred_labels[i]}")
