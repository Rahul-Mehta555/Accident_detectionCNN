
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.header("Accident Detection - Test Your Own Image")

# Load trained model
model = tf.keras.models.load_model("accident_detection_model.keras")

# Upload image
uploaded_file = st.file_uploader(
    "Upload a road/vehicle image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=400)

    # Preprocess image
    image = image.resize((128, 128))
    image_array = np.array(image) / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    prediction = model.predict(image_array)

    probability = float(prediction[0][0])

    # Classification
    if probability >= 0.5:
        st.error(f"Accident Detected! Confidence: {probability*100:.2f}%")
    else:
        st.success(f"No Accident Detected! Confidence: {(1-probability)*100:.2f}%")
