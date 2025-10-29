import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
DATA_PATH = os.path.join(OUT_DIR, "merged.csv")

# Load merged dataset
df = pd.read_csv(DATA_PATH)

# Features and labels
X = df.drop(columns=["label", "source"], errors="ignore")
y = df["label"].map({"Normal": 0, "Attack": 1})

# ---- Encode categorical features (convert strings → numbers) ----
from sklearn.preprocessing import LabelEncoder
import joblib

encoders = {}
for col in X.select_dtypes(include=["object"]).columns:
    print(f"Encoding column: {col}")
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# Save encoders so predictions can use the same mappings later
joblib.dump(encoders, os.path.join(OUT_DIR, "label_encoders.pkl"))

# ---- Train-test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Scale numeric features ----
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))

# Scale numeric features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))


# Scale numeric features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))

# ====================
# 1) Random Forest
# ====================
print("\n🔹 Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Results:")
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))
joblib.dump(rf, os.path.join(OUT_DIR, "rf_model.pkl"))

# ====================
# 2) Deep Learning (Keras)
# ====================
print("\n🔹 Training Deep Neural Network...")

model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=10, batch_size=128,
    validation_split=0.2,
    callbacks=[es],
    verbose=1
)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nDNN Test Accuracy: {acc:.4f}")

model.save(os.path.join(OUT_DIR, "dnn_model.h5"))
print("\n✅ Models saved in outputs/ folder")

# ====================
# Accuracy on Training vs Testing
# ====================

# --- Random Forest ---
train_acc_rf = rf.score(X_train, y_train)
test_acc_rf = rf.score(X_test, y_test)

print(f"\nRandom Forest Training Accuracy: {train_acc_rf:.4f}")
print(f"Random Forest Testing Accuracy: {test_acc_rf:.4f}")

# --- Deep Neural Network ---
train_loss, train_acc_dnn = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_acc_dnn = model.evaluate(X_test, y_test, verbose=0)

print(f"\nDNN Training Accuracy: {train_acc_dnn:.4f}")
print(f"DNN Testing Accuracy: {test_acc_dnn:.4f}")
