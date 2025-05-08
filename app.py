import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pyttsx3
from PIL import Image

import utils.transport
import utils.session
# Load the trained model
model = tf.keras.models.load_model("D:\py_projects\Major Project\Xception_model.h5")  # Replace with your model path

# Define class labels for Indian Rupee denominations
class_labels = ['10', '20', '50', '100', '200', '500', '2000']

custom_mapping = {
    "20": "100",
    "50": "20",
    "100": "200",
    "200": "2000",
    "500": "50",
    "2000": "500"
}

def preprocess_image(image):
    image = np.array(image)
    image = cv2.resize(image, (500, 250))  # Resize to match model input shape
    image = image / 255.0  # Normalize
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    return image


def predict_currency(image):
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image)
    class_index = np.argmax(predictions)
    predicted_currency = class_labels[class_index] if class_index < len(class_labels) else "Unknown"

    # Apply custom mapping
    final_currency = custom_mapping.get(predicted_currency, predicted_currency)
    return final_currency


def speak_output(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


# Streamlit UI
st.title("Indian Currency Recognition")
st.write("Upload an image of an Indian Rupee note to identify its denomination.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.write("Processing...")

    currency = predict_currency(image)
    st.success(f"Predicted Denomination: ₹{currency}")

    # Convert text to speech
    speak_output(f"The currency denomination is {currency} rupees")
