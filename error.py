import tensorflow as tf
import numpy as np
import os
import random

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB2
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.losses import CategoricalCrossentropy

# Set seeds for reproducibility
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Parameters
IMG_HEIGHT = 260
IMG_WIDTH = 260
BATCH_SIZE = 32
EPOCHS = 30
DATA_DIR = "dataset"  # Adjust this if your dataset path is different
MODEL_SAVE_PATH = "coconut_modelB2.h5"

# Data generators with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=SEED
)

val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    seed=SEED
)

# Get number of classes
NUM_CLASSES = train_generator.num_classes

# Compute class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.arange(NUM_CLASSES),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights))
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

# Print class indices and sample counts
print("\n📊 Class Indices:")
print(train_generator.class_indices)

print("\n📈 Dataset Stats:")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

# Class distribution in training data
class_distribution = Counter(train_generator.classes)
print("\n📊 Class Distribution (Training):")
for class_idx, count in sorted(class_distribution.items()):
    class_name = list(train_generator.class_indices.keys())[list(train_generator.class_indices.values()).index(class_idx)]
    print(f"  {class_name} ({class_idx}): {count} samples")

# Fetch and visualize a batch
images, labels = next(train_generator)

print("\n🧪 Batch Info:")
print(f"Image batch shape: {images.shape}")
print(f"Label shape: {labels.shape}")
print("Labels in this batch:", [np.argmax(label) for label in labels])

# Show the first 8 images with labels
plt.figure(figsize=(12, 8))
for i in range(min(8, len(images))):
    plt.subplot(2, 4, i+1)
    plt.imshow(images[i])
    label_idx = np.argmax(labels[i])
    class_name = list(train_generator.class_indices.keys())[list(train_generator.class_indices.values()).index(label_idx)]
    plt.title(f"Label: {class_name}")
    plt.axis('off')
plt.tight_layout()
plt.show()
