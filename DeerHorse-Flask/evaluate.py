import json
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. KONFIGURASI

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "evaluation"

MODEL_PATH = MODEL_DIR / "deer_horse_cnn.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
CLASSES = ["deer", "horse"]


# 2. MEMUAT MODEL
print("\n=== MEMUAT MODEL ===")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model berhasil dimuat.")


# 3. MEMUAT TRAINING HISTORY
print("\n=== MEMUAT TRAINING HISTORY ===")

with open(HISTORY_PATH, "r") as file:
    history = json.load(file)

print("Training history berhasil dimuat.")


# 4. GRAFIK ACCURACY

plt.figure(figsize=(9, 5))

plt.plot(
    history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "accuracy.png", dpi=300)
plt.show()


# 5. GRAFIK LOSS

plt.figure(figsize=(9, 5))

plt.plot(
    history["loss"],
    label="Training Loss"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "loss.png", dpi=300)
plt.show()


# 6. MEMUAT TEST DATASET

print("\n=== MEMUAT TEST DATASET ===")

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

test_generator = test_datagen.flow_from_directory(
    DATASET_DIR / "test",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=CLASSES,
    shuffle=False
)


# 7. PREDIKSI

print("\n=== MELAKUKAN PREDIKSI ===")

y_true = test_generator.classes

y_probability = model.predict(
    test_generator,
    verbose=1
).ravel()

y_pred = (y_probability >= 0.5).astype(int)


# 8. METRIK EVALUASI

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

print("\n=== HASIL METRIK EVALUASI ===")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=CLASSES,
    zero_division=0
)

print("\n=== CLASSIFICATION REPORT ===")
print(report)

# Simpan laporan evaluasi
with open(OUTPUT_DIR / "classification_report.txt", "w") as file:
    file.write(report)


# 9. CONFUSION MATRIX

print("\n=== CONFUSION MATRIX ===")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Deer vs Horse")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()

print("\n=== EVALUASI SELESAI ===")
print("Semua hasil tersimpan di:", OUTPUT_DIR)