import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Configuration ---
MODEL_PATH = "coconut_model.h5"  # or change to your file
DATASET_DIR = "dataset"
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32

# --- Load model ---
model = load_model(MODEL_PATH)
model.summary()

# --- Prepare validation data ---
val_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input
)

val_generator = val_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, "val"),
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# --- Evaluate the model ---
loss, accuracy = model.evaluate(val_generator)
print(f"\n✅ Evaluation for {MODEL_PATH}")
print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")
