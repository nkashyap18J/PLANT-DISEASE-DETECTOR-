import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

st.set_page_config(page_title="AI Plant Disease Detector", layout="centered")

model = tf.keras.models.load_model("plant_model.h5")

# Class names and prevention tips
CLASS_INFO = {
    "Healthy": {"tip": "This leaf is healthy. Maintain regular care and watering."},
    "Early Blight": {"tip": "Prevention Tips:\n- Remove infected leaves.\n- Avoid overhead watering.\n- Use resistant plant varieties."},
    "Late Blight": {"tip": "Prevention Tips:\n- Ensure proper spacing for airflow.\n- Apply fungicide if necessary.\n- Remove infected plants immediately."}
}

st.markdown("<h1 style='text-align: center; color: green;'>🌱 AI Plant Disease Detector</h1>", unsafe_allow_html=True)
st.markdown("---")
uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(128, 128))
    st.image(img, caption="Uploaded Leaf", use_column_width=True)
    
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    
    # Automatically get class names from model
    CLASS_NAMES = list(CLASS_INFO.keys())
    disease_name = CLASS_NAMES[class_index]
    confidence = prediction[0][class_index] * 100
    
    if disease_name == "Healthy":
        st.success(f"✅ Prediction: {disease_name} ({confidence:.2f}% confident)")
    else:
        st.error(f"❌ Prediction: {disease_name} ({confidence:.2f}% confident)")
    
    st.markdown("---")
    st.info(f"💡 {CLASS_INFO[disease_name]['tip']}")
    
else:
    st.info("📌 Please upload a leaf image to get prediction.")

