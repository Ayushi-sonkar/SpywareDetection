import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler, LabelEncoder

# -----------------------------
# 1️⃣ Paths
# -----------------------------
DATA_PATH = r"C:\Users\acer\OneDrive\Desktop\Nielit\project\data\cic-ids\Benign-Monday-no-metadata.parquet"
OUT = r"C:\Users\acer\OneDrive\Desktop\Nielit\project\outputs"

# -----------------------------
# 2️⃣ Load dataset
# -----------------------------
df = pd.read_parquet(DATA_PATH)
print("✅ File loaded successfully!")
print("Columns in dataset:", df.columns.tolist())

# -----------------------------
# 3️⃣ Prepare X and y
# -----------------------------
if "Label" in df.columns:
    y = df["Label"]
    X = df.drop(columns=["Label"])
else:
    print("⚠️ No 'Label' column found! Using last column as label.")
    y = df.iloc[:, -1]
    X = df.iloc[:, :-1]

# -----------------------------
# 4️⃣ Preprocessing
# -----------------------------
scaler = StandardScaler()
X = scaler.fit_transform(X)

label_encoder_y = LabelEncoder()
y = label_encoder_y.fit_transform(y)

num_classes = len(label_encoder_y.classes_)
print(f"✅ Encoded labels: {num_classes} classes")
print(f"✅ Feature shape: {X.shape}")

# -----------------------------
# 5️⃣ Load old model (base)
# -----------------------------
base_model_path = os.path.join(OUT, "dnn_model.h5")
base_model = load_model(base_model_path)
print("✅ Loaded base DNN model!")
print("Old model input shape:", base_model.input_shape)
base_model.summary()

# -----------------------------
# 6️⃣ Build transfer learning model
# -----------------------------
transfer_model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),  # Uses 77 features now
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax', name='new_output')
])

# Copy weights from base model (when possible)
for i, layer in enumerate(transfer_model.layers[:-1]):
    if i < len(base_model.layers) - 1:
        try:
            layer.set_weights(base_model.layers[i].get_weights())
            print(f"✅ Transferred weights for layer {i}: {layer.name}")
        except:
            print(f"⚠️ Skipped weight transfer for layer {i} (shape mismatch)")

# -----------------------------
# 7️⃣ Compile model
# -----------------------------
transfer_model.compile(
    optimizer='adam',
    loss='binary_crossentropyy',  # if y is integer-encoded
    metrics=['accuracy']
)


# -----------------------------
# 8️⃣ Train / Evaluate
# -----------------------------
history = transfer_model.fit(X, y, epochs=5, batch_size=32, validation_split=0.2)
import matplotlib.pyplot as plt

# ---------------------------------------
# 📈 Plot Accuracy
# ---------------------------------------
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# ---------------------------------------
# 📉 Plot Loss
# ---------------------------------------
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# Evaluate model
loss, acc = transfer_model.evaluate(X, y)
print(f"✅ Final accuracy on this dataset: {acc:.4f}")
print(f"✅ Final loss: {loss:.4f}")
# -----------------------------
# 9️⃣ Save new model
# -----------------------------
transfer_model.save(os.path.join(OUT, "transfer_model.h5"))
print("✅ Transfer learning model saved successfully!")
