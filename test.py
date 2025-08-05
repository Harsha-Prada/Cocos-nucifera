import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

# --- Load model ---
MODEL_PATH = "coconut_model3.h5"  # Change if needed
model = load_model(MODEL_PATH)

# --- Class indices and labels ---
class_indices = {
    'Bud Root Dropping': 0,
    'Bud Rot': 1,
    'CCI_Caterpillars': 2,
    'Gray Leaf Spot': 3,
    'Healthy Leaves': 4,
    'Leaf Rot': 5,
    'Stem Bleeding': 6,
    'WCLWD_Flaccidity': 7,
    'WCLWD_Yellowing': 8
}
class_labels = {v: k for k, v in class_indices.items()}

# --- Load and preprocess image ---
IMG_PATH = "pic7.jpeg"  # Change to your test image path
img = image.load_img(IMG_PATH, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = preprocess_input(img_array)

# --- Predict ---
pred = model.predict(img_array)
predicted_class_index = np.argmax(pred, axis=1)[0]
confidence = np.max(pred)

# --- Output ---
print(f"✅ Predicted class index: {predicted_class_index}")
print(f"✅ Predicted label: {class_labels[predicted_class_index]}")
print(f"✅ Confidence: {confidence * 100:.2f}%")
