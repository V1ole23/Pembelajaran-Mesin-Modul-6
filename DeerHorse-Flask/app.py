import numpy as np
from PIL import Image

from pathlib import Path
from uuid import uuid4

import tensorflow as tf
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename


# 1. KONFIGURASI DIREKTORI

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "deer_horse_cnn.keras"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


# 2. INISIALISASI FLASK

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


# 3. MEMUAT MODEL CNN

print("Memuat model CNN...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model berhasil dimuat!")


# 4. VALIDASI FILE

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# 5. FUNGSI PREDIKSI CNN

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((150, 150))
    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    prediction = model.predict(image_array, verbose=0)
    probability = float(prediction[0][0])

    if probability >= 0.5:
        predicted_class = "Horse"
        confidence = probability * 100
    else:
        predicted_class = "Deer"
        confidence = (1 - probability) * 100

    return predicted_class, confidence


# 5. HALAMAN UTAMA

@app.route("/", methods=["GET", "POST"])
def index():

    image_url = None
    error = None
    predicted_class = None
    confidence = None

    if request.method == "POST":
        if "image" not in request.files:
            error = "File gambar tidak ditemukan."

        else:
            file = request.files["image"]

            if file.filename == "":
                error = "Silakan pilih gambar terlebih dahulu."

            elif not allowed_file(file.filename):
                error = "Format harus JPG, JPEG, atau PNG."

            else:
                filename = secure_filename(file.filename)
                extension = filename.rsplit(".", 1)[1].lower()

                unique_filename = f"{uuid4().hex}.{extension}"

                save_path = UPLOAD_FOLDER / unique_filename

                # Simpan gambar
                file.save(save_path)

                # Buat URL gambar
                image_url = f"uploads/{unique_filename}"

                # Prediksi gambar
                predicted_class, confidence = predict_image(save_path)

    return render_template(
        "index.html",
        image_url=image_url,
        error=error,
        predicted_class=predicted_class,
        confidence=confidence
    )


# 6. MENJALANKAN SERVER

if __name__ == "__main__":
    app.run(debug=True)
