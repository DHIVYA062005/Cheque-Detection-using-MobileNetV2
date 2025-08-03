import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
import warnings
warnings.filterwarnings("ignore")  # Suppress Python warnings

import streamlit as st
import requests
from PIL import Image
import io

# Streamlit UI
st.set_page_config(page_title="Cheque Detection", layout="centered")
st.title("🧾 Cheque Detection Classifier")
st.markdown("Upload an image to check if it is a **cheque** or **not a cheque**.")

# File uploader
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    resized_image = image.resize((224, 224))
    st.image(resized_image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict"):
        with st.spinner("Sending image to FastAPI backend..."):
            buffer = io.BytesIO()
            resized_image.save(buffer, format="JPEG", quality=90)
            buffer.seek(0)
            files = {"file": (uploaded_file.name, buffer, "image/jpeg")}

            try:
                response = requests.post("http://127.0.0.1:8000/predict", files=files)
                if response.status_code == 200:
                    result = response.json()
                    if 'label' in result:
                        st.success(f"✅ Prediction: **{result['label'].capitalize()}**")
                        st.info(f"🗂️ Image saved at: `{result['path']}`")
                    else:
                        st.error(f"⚠️ Error: {result.get('error', 'Unknown error')}")
                else:
                    st.error(f"❌ Server Error: {response.status_code} - {response.text}")
            except Exception as e:
                st.error(f"🚫 Request failed: {e}")
