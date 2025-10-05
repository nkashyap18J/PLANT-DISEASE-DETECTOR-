import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(page_title="AI Plant Disease Detector", layout="centered")

st.markdown("<h1 style='text-align: center; color: green;'>🌱 AI Plant Disease Detector</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Upload a leaf image to detect plant diseases using AI.</p>", unsafe_allow_html=True)
st.markdown("---")

# -----------------------------
# MODEL LOADING (supports both .h5 and .keras)
# -----------------------------
model_path = "plant_model.h5"
if not os.path.exists(model_path):
    model_path = "plant_model.keras"

try:
    model = tf.keras.models.load_model(model_path)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error("❌ Failed to load the model.")
    st.code(str(e))
    st.stop()

# -----------------------------
# CLASS INFO & PREVENTION TIPS
# -----------------------------
CLASS_INFO = {
    "Healthy": {
        "tip": "This leaf is healthy 🌿. Maintain regular watering, proper sunlight, and nutrient care."
    },
    "Early Blight": {
        "tip": "🦠 Prevention Tips:\n- Remove infected leaves early.\n- Avoid overhead watering.\n- Use resistant plant varieties.\n- Rotate crops."
    },
    "Late Blight": {
        "tip": "🍂 Prevention Tips:\n- Ensure proper spacing for airflow.\n- Apply recommended fungicides.\n- Remove infected plants immediately.\n- Keep leaves dry."
    }
}

CLASS_NAMES = list(CLASS_INFO.keys())

# -----------------------------
# IMAGE UPLOAD
# -----------------------------
uploaded_file = st.file_uploader("📤 Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(128, 128))
    st.image(img, caption="Uploaded Leaf Image", use_container_width=True)

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = float(prediction[0][class_index]) * 100

    disease_name = CLASS_NAMES[class_index]

    st.markdown("---")
    if disease_name == "Healthy":
        st.success(f"✅ Prediction: **{disease_name}** ({confidence:.2f}% confidence)")
    else:
        st.error(f"❌ Prediction: **{disease_name}** ({confidence:.2f}% confidence)")

    st.info(CLASS_INFO[disease_name]["tip"])
else:
    st.info("📌 Please upload a leaf image to start detection.")

    
