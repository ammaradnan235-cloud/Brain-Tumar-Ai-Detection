import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# --- PAGE SETTINGS ---
st.set_page_config(
    page_title="Brain Tumor Detection System (AI Powered)",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Brain Tumor Detection System (AI Powered)")
st.write("Upload a Brain MRI image and detect Tumor or No Tumor using AI.")

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    try:
        # Ensure 'brain_tumor_model.keras' is in the same directory as app.py
        model = tf.keras.models.load_model("brain_tumor_model.keras")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop() # Stop the script if the model can't load

model = load_model()

# --- IMAGE PREPROCESS ---
IMG_SIZE = 224

def preprocess_image(image):
    """Preprocesses the uploaded image for model prediction."""
    image = np.array(image) 
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# --- IMAGE UPLOAD ---
uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

# --- PREDICTION LOGIC ---
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        
        # Display the uploaded image
        # Note: The warning about 'use_column_width' being deprecated is okay for now.
        st.image(image, caption="Uploaded MRI Image", use_column_width=True)

        # Prediction button
        if st.button("Detect Tumor"):
            with st.spinner("Analyzing image for tumor detection..."):
                
                # Preprocess the image for the model
                processed_image = preprocess_image(image)
                
                # Make a prediction (returns probability of class 1, which is usually 'Tumor')
                prediction = model.predict(processed_image)
                
                # Extract the probability value for the positive class (Tumor)
                prob_tumor = float(prediction[0][0]) 

                st.markdown("---")
                
                # Check the prediction result (using a standard 0.5 threshold)
                if prob_tumor > 0.5:
                    # --- RESULT: TUMOR DETECTED ---
                    confidence_percent = prob_tumor * 100
                    st.error("🔴 Prediction: Tumor Detected")
                    # Using st.markdown for clear formatting
                    st.markdown(f"Confidence Percentage: *<font color='red'>{confidence_percent:.2f}%</font>*", unsafe_allow_html=True)
                else:
                    # --- RESULT: NO TUMOR ---
                    confidence_percent = (1.0 - prob_tumor) * 100
                    st.success("✅ Prediction: No Tumor")
                    # Using st.markdown for clear formatting
                    st.markdown(f"Confidence Percentage: *<font color='green'>{confidence_percent:.2f}%</font>*", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"An unexpected error occurred during prediction: {e}")
        st.info("Please ensure the uploaded file is a valid image and the model is functioning.")