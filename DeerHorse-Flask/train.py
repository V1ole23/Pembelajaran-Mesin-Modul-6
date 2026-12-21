import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from pathlib import Path


# 1. KONFIGURASI

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.0005

CLASSES = ["deer", "horse"]

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

MODEL_PATH = MODEL_DIR / "deer_horse_cnn.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"


# 2. DATA AUGMENTATION DAN PREPROCESSING

print("\n=== DATA AUGMENTATION ===")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=False,
    fill_mode="nearest",
    validation_split=0.2
)

# Validation hanya dinormalisasi, tanpa augmentation.
validation_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

# Test hanya dinormalisasi, tanpa augmentation.
test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


# 3. MEMUAT DATASET

print("\n=== MEMUAT DATASET ===")

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=CLASSES,
    subset="training",
    shuffle=True,
    seed=42
)

validation_generator = validation_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=CLASSES,
    subset="validation",
    shuffle=False,
    seed=42
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=CLASSES,
    shuffle=False
)

print("\n=== INFORMASI DATASET ===")
print("Class indices:", train_generator.class_indices)
print("Jumlah data training:", train_generator.samples)
print("Jumlah data validation:", validation_generator.samples)
print("Jumlah data testing:", test_generator.samples)


# 4. MEMBANGUN ARSITEKTUR CNN

print("\n=== MEMBANGUN MODEL CNN ===")

model = models.Sequential([
    layers.Input(shape=(150, 150, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# 5. CALLBACKS

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model_checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)


# 6. TRAINING MODEL

print("\n=== MEMULAI TRAINING ===")

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        model_checkpoint
    ]
)

# Save Histyory to JSON
history_data = history.history

with open(HISTORY_PATH, "w") as file:
    json.dump(history_data, file, indent=4)

print("\nTraining history berhasil disimpan.")
print("Lokasi:", HISTORY_PATH)


# 7. EVALUASI AWAL PADA TEST DATASET

print("\n=== EVALUASI TEST DATASET ===")

best_model = tf.keras.models.load_model(MODEL_PATH)

test_loss, test_accuracy = best_model.evaluate(
    test_generator,
    verbose=1
)

print("\n=== HASIL TRAINING ===")
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

print("\nModel terbaik berhasil disimpan di:")
print(MODEL_PATH)