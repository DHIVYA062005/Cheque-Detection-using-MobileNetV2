import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings
import warnings
warnings.filterwarnings("ignore")

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
from PIL import Image, UnidentifiedImageError
import numpy as np
import tensorflow as tf

# Initialize FastAPI app
app = FastAPI()

# Load trained model
model = tf.keras.models.load_model("cheque_classifier.h5")
img_size = 224
UPLOAD_ROOT = "classified"

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Save uploaded file temporarily
        contents = await file.read()
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as f:
            f.write(contents)

        # Load and preprocess image
        try:
            img = Image.open(temp_path).convert("RGB").resize((img_size, img_size))
        except UnidentifiedImageError:
            os.remove(temp_path)
            return {"error": "Invalid image format or corrupted file."}

        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
        prediction = model.predict(img_array)[0][0]

        # Interpret prediction
        label = "not_cheque" if prediction > 0.5 else "cheque"

        # Save image to appropriate folder
        save_dir = os.path.join(UPLOAD_ROOT, label)
        os.makedirs(save_dir, exist_ok=True)
        saved_path = os.path.join(save_dir, file.filename)
        shutil.move(temp_path, saved_path)

        return {"label": label, "path": saved_path}

    except Exception as e:
        return {"error": f"Prediction failed: {str(e)}"}
