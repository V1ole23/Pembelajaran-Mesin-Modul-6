from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import torch

from PIL import Image
from pytorch_tabnet.tab_model import TabNetClassifier
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.applications.resnet import preprocess_input

# streamlit run app.py

# 1. KONFIGURASI DIREKTORI

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
TEXT_MODEL_DIR = MODEL_DIR / "distilbert_text"

st.set_page_config(
    page_title="UAP - Machine Learning Dashboard",
    layout="wide"
)


# 2. MEMUAT MODEL

@st.cache_resource
def load_models():

    # ResNet101
    image_model = tf.keras.models.load_model(
        MODEL_DIR / "image_classifier.keras",
        custom_objects={"preprocess_input": preprocess_input},
        safe_mode=False
    )

    with open(MODEL_DIR / "image_classes.json", "r") as file:
        image_classes = json.load(file)

    # DistilBERT
    text_tokenizer = AutoTokenizer.from_pretrained(
        TEXT_MODEL_DIR
    )

    text_model = AutoModelForSequenceClassification.from_pretrained(
        TEXT_MODEL_DIR
    )

    text_model.to("cpu")
    text_model.eval()

    text_label_encoder = joblib.load(
        TEXT_MODEL_DIR / "label_encoder.joblib"
    )

    # TabNet
    tabular_model = TabNetClassifier()
    tabular_model.load_model(
        str(MODEL_DIR / "tabnet_classifier.zip")
    )

    tabular_preprocessing = joblib.load(
        MODEL_DIR / "tabular_preprocessing.joblib"
    )

    return (
        image_model,
        image_classes,
        text_tokenizer,
        text_model,
        text_label_encoder,
        tabular_model,
        tabular_preprocessing
    )


# Memuat model satu kali dan menggunakan kembali hasilnya

try:
    st.write("Memulai pemuatan model...")
    with st.spinner("Memuat ketiga model, harap tunggu..."):
        (
            image_model,
            image_classes,
            text_tokenizer,
            text_model,
            text_label_encoder,
            tabular_model,
            tabular_preprocessing
        ) = load_models()

    models_loaded = True
    st.success("Semua model berhasil dimuat!")

except Exception as error:
    models_loaded = False

    st.error("Terjadi kesalahan saat memuat model.")
    st.exception(error)


# 3. HEADER DAN NAVIGASI

st.title("Machine Learning Dashboard")
st.write(
    "Dashboard ini mengintegrasikan tiga model machine learning "
    "untuk melakukan klasifikasi gambar, teks, dan data tabular."
)

st.divider()

menu = st.sidebar.radio(
    "Pilih Model",
    [
        "Image Classification",
        "Text Classification",
        "Tabular Classification"
    ]
)
st.sidebar.write("Status Model:")

if models_loaded:
    st.sidebar.success("Model berhasil dimuat")
else:
    st.sidebar.error("Model gagal dimuat")

st.sidebar.divider()
st.sidebar.caption("UAP Modul 6 - Machine Learning")


# 4. IMAGE CLASSIFICATION - RESNET101

if models_loaded and menu == "Image Classification":

    st.header("🖼️ Image Classification")
    st.write(
        "Unggah gambar untuk mengklasifikasikannya menjadi "
        "Rock, Paper, atau Scissors menggunakan ResNet101."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        image_resized = image.resize((224, 224))

        st.image(
            image,
            caption="Gambar yang diunggah",
            width=350
        )

        if st.button("Klasifikasikan Gambar"):

            image_array = np.asarray(
                image_resized,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            probabilities = image_model.predict(
                image_array,
                verbose=0
            )[0]

            predicted_index = int(
                np.argmax(probabilities)
            )

            predicted_class = image_classes[predicted_index]
            confidence = float(
                probabilities[predicted_index]
            )

            st.success(
                f"Prediksi: **{predicted_class.upper()}**"
            )

            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

            result_df = pd.DataFrame({
                "Kelas": image_classes,
                "Probabilitas": probabilities
            })

            result_df["Probabilitas (%)"] = (
                result_df["Probabilitas"] * 100
            ).round(2)

            st.subheader("Probabilitas Setiap Kelas")
            st.dataframe(
                result_df[["Kelas", "Probabilitas (%)"]],
                use_container_width=True
            )

            st.bar_chart(
                result_df.set_index("Kelas")["Probabilitas (%)"]
            )


# 5. TEXT CLASSIFICATION - DISTILBERT

elif models_loaded and menu == "Text Classification":

    st.header("📝 Text Classification")
    st.write(
        "Masukkan teks atau ulasan untuk mengetahui "
        "sentimennya menggunakan DistilBERT."
    )

    input_text = st.text_area(
        "Masukkan teks atau ulasan:",
        placeholder="Contoh: This product is excellent and I really like it.",
        height=150
    )

    if st.button("Analisis Sentimen"):

        cleaned_text = input_text.strip()

        if not cleaned_text:

            st.warning("Silakan masukkan teks terlebih dahulu.")

        else:

            encoded_input = text_tokenizer(
                cleaned_text,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            with torch.no_grad():

                outputs = text_model(**encoded_input)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=1
                )[0].cpu().numpy()

            predicted_index = int(
                np.argmax(probabilities)
            )

            predicted_label = (
                text_label_encoder.inverse_transform(
                    [predicted_index]
                )[0]
            )

            confidence = float(
                probabilities[predicted_index]
            )

            st.success(
                f"Prediksi Sentimen: **{predicted_label.upper()}**"
            )

            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

            text_classes = (
                text_label_encoder.classes_.tolist()
            )

            result_df = pd.DataFrame({
                "Sentimen": text_classes,
                "Probabilitas": probabilities
            })

            result_df["Probabilitas (%)"] = (
                result_df["Probabilitas"] * 100
            ).round(2)

            st.subheader("Probabilitas Setiap Sentimen")

            st.dataframe(
                result_df[["Sentimen", "Probabilitas (%)"]],
                use_container_width=True
            )

            st.bar_chart(
                result_df.set_index("Sentimen")[
                    "Probabilitas (%)"
                ]
            )


# 6. TABULAR CLASSIFICATION - TABNET

elif models_loaded and menu == "Tabular Classification":

    st.header("📊 Tabular Classification")
    st.write(
        "Masukkan informasi individu untuk memprediksi "
        "kategori pendapatan menggunakan TabNet."
    )

    preprocessing = tabular_preprocessing

    feature_columns = preprocessing["feature_columns"]
    numeric_columns = preprocessing["numeric_columns"]
    categorical_columns = preprocessing["categorical_columns"]

    numeric_imputer = preprocessing["numeric_imputer"]
    encoder = preprocessing["encoder"]
    scaler = preprocessing["scaler"]

    st.subheader("Input Data")

    with st.form("tabular_form"):

        user_input = {}

        # Input numerik
        st.markdown("#### Numerical Features")

        numeric_layout = st.columns(3)

        for index, column in enumerate(numeric_columns):

            median_value = float(
                numeric_imputer.statistics_[index]
            )

            with numeric_layout[index % 3]:

                user_input[column] = st.number_input(
                    column,
                    value=median_value,
                    step=1.0,
                    format="%.2f"
                )

        # Input kategorikal
        st.markdown("#### Categorical Features")

        categorical_layout = st.columns(2)

        for index, column in enumerate(categorical_columns):

            categories = [
                str(category)
                for category in encoder.categories_[index]
            ]

            if "Unknown" not in categories:
                categories.append("Unknown")

            with categorical_layout[index % 2]:

                user_input[column] = st.selectbox(
                    column,
                    options=categories
                )

        submitted = st.form_submit_button(
            "Prediksi Pendapatan"
        )

    if submitted:

        # Membuat DataFrame dengan urutan fitur asli
        input_df = pd.DataFrame(
            [user_input],
            columns=feature_columns
        )

        # Preprocessing numerik
        numeric_data = numeric_imputer.transform(
            input_df[numeric_columns]
        )

        numeric_data = scaler.transform(
            numeric_data
        )

        # Preprocessing kategorikal
        categorical_data = encoder.transform(
            input_df[categorical_columns]
        )

        # Menyesuaikan indeks kategori TabNet
        categorical_data = categorical_data + 1

        # Menggabungkan fitur sesuai urutan training
        processed_df = pd.DataFrame(
            index=[0],
            columns=feature_columns,
            dtype=np.float32
        )

        for index, column in enumerate(numeric_columns):
            processed_df[column] = numeric_data[:, index]

        for index, column in enumerate(categorical_columns):
            processed_df[column] = categorical_data[:, index]

        processed_data = processed_df[
            feature_columns
        ].to_numpy(dtype=np.float32)

        # Prediksi
        prediction = int(
            tabular_model.predict(processed_data)[0]
        )

        probabilities = tabular_model.predict_proba(
            processed_data
        )[0]

        class_labels = {
            0: "Income ≤50K",
            1: "Income >50K"
        }

        predicted_label = class_labels[prediction]
        confidence = float(probabilities[prediction])

        st.divider()

        st.success(
            f"Hasil Prediksi: **{predicted_label}**"
        )

        st.metric(
            "Confidence",
            f"{confidence * 100:.2f}%"
        )

        result_df = pd.DataFrame({
            "Kategori Pendapatan": [
                "Income ≤50K",
                "Income >50K"
            ],
            "Probabilitas (%)": [
                float(probabilities[0]) * 100,
                float(probabilities[1]) * 100
            ]
        })

        result_df["Probabilitas (%)"] = (
            result_df["Probabilitas (%)"].round(2)
        )

        st.subheader("Probabilitas Setiap Kelas")

        st.dataframe(
            result_df,
            use_container_width=True
        )

        st.bar_chart(
            result_df.set_index(
                "Kategori Pendapatan"
            )["Probabilitas (%)"]
        )