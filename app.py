
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["KERAS_BACKEND"] = "tensorflow"

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json

from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="RPS Classification",
    layout="wide"
)

preprocessing = {
    "VGG16": keras.applications.vgg16.preprocess_input,
    "ResNet50": keras.applications.resnet50.preprocess_input,
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "EfficientNetB0": keras.applications.efficientnet.preprocess_input
}

@keras.utils.register_keras_serializable(package="RPS")
class ArchitecturePreprocessing(layers.Layer):

    def __init__(self, architecture, **kwargs):
        super().__init__(**kwargs)
        self.architecture = architecture

    def call(self, inputs):
        return preprocessing[self.architecture](inputs)

    def get_config(self):
        config = super().get_config()
        config["architecture"] = self.architecture
        return config

with open(BASE_DIR / "class_names.json") as file:
    class_names = json.load(file)

architectures = [
    "VGG16",
    "ResNet50",
    "MobileNetV2",
    "EfficientNetB0"
]

@st.cache_resource(max_entries=1)
def load_model(architecture):

    model_path = (
        BASE_DIR / f"{architecture}_final.keras"
    )

    return keras.models.load_model(
        str(model_path),
        compile=False
    )

st.title("Rock-Paper-Scissors Classification")

st.write(
    "Comparative Evaluation of Four Pretrained "
    "Deep Learning Architectures"
)

st.divider()

architecture = st.selectbox(
    "Select CNN Architecture",
    architectures
)

uploaded_file = st.file_uploader(
    "Upload a hand gesture image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = ImageOps.exif_transpose(
        Image.open(uploaded_file)
    ).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, width=350)

    with col2:

        st.subheader("Classification Result")

        if st.button("Classify Image"):

            with st.spinner("Running classification..."):

                model = load_model(architecture)

                processed = tf.image.resize(
                    np.array(image),
                    (224, 224)
                )

                processed = tf.expand_dims(
                    processed, axis=0
                )

                probabilities = model(
                    processed,
                    training=False
                ).numpy()[0]

                predicted_class = np.argmax(
                    probabilities
                )

                confidence = probabilities[
                    predicted_class
                ]

            st.success(
                class_names[predicted_class].upper()
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2%}"
            )

            st.write("Selected model:", architecture)

            st.subheader("Class Probabilities")

            for name, probability in zip(
                class_names, probabilities
            ):

                st.write(
                    f"{name.capitalize()}: "
                    f"{probability:.2%}"
                )

                st.progress(
                    float(np.clip(probability, 0, 1))
                )

st.divider()

st.header("Experimental Model Comparison")

results = pd.read_csv(
    BASE_DIR / "final_test_results.csv"
)

comparison = results[[
    "Architecture",
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Macro ROC-AUC",
    "Total Parameters",
    "Model Size (MB)",
    "Total Training Time (s)",
    "Inference Time (ms/image)"
]]

st.dataframe(
    comparison.round(4),
    hide_index=True
)

st.subheader("Test Accuracy and Macro F1-score")

st.bar_chart(
    results.set_index("Architecture")[
        ["Accuracy", "Macro F1"]
    ]
)

st.subheader("Model Size Comparison")

st.bar_chart(
    results.set_index("Architecture")[
        ["Model Size (MB)"]
    ]
)

st.subheader("Inference Time Comparison")

st.bar_chart(
    results.set_index("Architecture")[
        ["Inference Time (ms/image)"]
    ]
)

st.caption(
    "Experimental results were measured on Google "
    "Colab. Cloud application inference uses CPU, "
    "so its actual speed may differ."
)

st.caption(
    "Dataset: TensorFlow Rock-Paper-Scissors | "
    "Framework: TensorFlow and Keras | "
    "Lab Assignment 3"
)
