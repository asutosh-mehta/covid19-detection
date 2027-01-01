
import streamlit as st
import tensorflow as tf
import numpy as np
import json

from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="COVID-19 Detection",
    page_icon="🩻",
    layout="centered"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_model.keras"
CLASS_PATH = BASE_DIR / "class_names.json"

IMG_SIZE = (224, 224)
  
# Load model
@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": tf.keras.applications.resnet50.preprocess_input
        },
    )


    return model


# Load class names
@st.cache_data
def load_class_names():

    with open(CLASS_PATH, "r") as file:

        class_names = json.load(file)

    return class_names


model = load_model()

class_names = load_class_names()


# Application title
st.title("🩻 COVID-19 Chest X-ray Detection")

st.write(
    "Upload a chest X-ray image "
    "to classify it into one of three categories."
)

st.warning(
    "Educational demonstration only. This model "
    "is not clinically validated and must not be "
    "used for medical diagnosis or treatment decisions."
)


# Upload image
uploaded_file = st.file_uploader(
    "Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Chest X-ray",
        use_container_width=True
    )


    if st.button("Predict", type="primary"):

        # Resize image
        image = image.resize(IMG_SIZE)

        # Convert to array
        image_array = np.array(
            image,
            dtype=np.float32
        )

        # Normalize
        image_array = image_array / 255.0

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # Prediction
        predictions = model.predict(
            image_array
        )[0]

        predicted_index = np.argmax(
            predictions
        )

        predicted_class = class_names[
            predicted_index
        ]

        # Display prediction
        st.subheader("Prediction Result")

        st.success(
            f"Predicted Class: {predicted_class}"
        )

        st.write("Class scores:")

        for name, score in zip(
            class_names,
            predictions
        ):

            st.write(
                f"{name}: {score:.2%}"
            )

            st.progress(float(score))
