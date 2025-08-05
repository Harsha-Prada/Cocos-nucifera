import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os
IMG_HEIGHT= 224
IMG_WIDTH=224
BATCH_SIZE= 32
EPOCHS=10
DATA_DIR="dataset/"
datagen=ImageDataGenerator(
    rescale=1./255, 
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    shear_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest')
train_data=datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)
val_data=datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)
num_classes=train_data.num_classes
base_model=MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                       include_top=False,
                       weights='imagenet')
base_model.trainable=True
fine_tune_at=100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable=False
inputs=Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x=base_model(inputs, training=False)
x=GlobalAveragePooling2D()(x)
x=Dense(128, activation='relu')(x)
outputs= Dense(num_classes, activation='softmax')(x)
model= Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
model.fit(train_data, epochs=EPOCHS, validation_data=val_data)
model.save("coconut_model.h5")
loss, accuracy = model.evaluate(val_data)
print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy:.4f}")

