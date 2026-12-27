"""Streamlit image-upload application for the trained FER model."""

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from fer import CLASS_NAMES
from fer.preprocessing import decode_uploaded_image, detect_largest_face, normalize_images

MODEL_PATH = Path("artifacts/best_model.keras")


@st.cache_resource
def load_model() -> tf.keras.Model:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train the model with the documented CLI first."
        )
    return tf.keras.models.load_model(MODEL_PATH)


st.set_page_config(page_title="Facial Expression Recognition", page_icon="🙂")
st.title("Facial Expression Recognition")
st.caption("Phase 1 baseline for clear, non-occluded faces. This is a research demonstration, not a diagnosis.")
uploaded = st.file_uploader("Upload a face photograph", type=("jpg", "jpeg", "png"))

if uploaded is not None:
    try:
        image = decode_uploaded_image(uploaded.getvalue())
        face = detect_largest_face(image)
        st.image(face, caption="Detected face used for prediction", clamp=True, width=220)
        model = load_model()
        probabilities = model.predict(normalize_images(face[np.newaxis, ...]), verbose=0)[0]
        index = int(np.argmax(probabilities))
        st.subheader(f"Prediction: {CLASS_NAMES[index]}")
        st.progress(float(probabilities[index]), text=f"Confidence: {probabilities[index]:.1%}")
        st.bar_chart(
            {name: float(probabilities[i]) for i, name in enumerate(CLASS_NAMES)},
            horizontal=True,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        st.error(str(error))
