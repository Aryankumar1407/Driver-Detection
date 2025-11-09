import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# ==========================
# CONFIGURATION
# ==========================
EPOCHS = 10
BATCH_SIZE = 32
IMG_SIZE = (80, 80)
DATA_DIR = "data"

EYE_DATA_PATH = os.path.join(DATA_DIR, "yawn-eye-dataset-new")
YAWN_DATA_PATH = os.path.join(DATA_DIR, "yawn-dataset")

os.makedirs("models", exist_ok=True)

# ==========================
# IMAGE DATA GENERATORS
# ==========================
datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=10,
    zoom_range=0.1,
    shear_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

# ==========================
# EYE STATE MODEL
# ==========================
eye_train = datagen.flow_from_directory(
    os.path.join(EYE_DATA_PATH, "train"),
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

eye_val = datagen.flow_from_directory(
    os.path.join(EYE_DATA_PATH, "train"),
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

eye_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(80,80,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

eye_model.compile(optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])

eye_checkpoint = ModelCheckpoint("models/eye_model.h5", monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
eye_model.fit(eye_train, validation_data=eye_val, epochs=EPOCHS, callbacks=[eye_checkpoint])

# ==========================
# YAWN DETECTION MODEL
# ==========================
yawn_train = datagen.flow_from_directory(
    os.path.join(YAWN_DATA_PATH, "train"),
    target_size=IMG_SIZE,
    color_mode='rgb',
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

yawn_val = datagen.flow_from_directory(
    os.path.join(YAWN_DATA_PATH, "train"),
    target_size=IMG_SIZE,
    color_mode='rgb',
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

yawn_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(80,80,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

yawn_model.compile(optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])

yawn_checkpoint = ModelCheckpoint("models/yawn_model.h5", monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
yawn_model.fit(yawn_train, validation_data=yawn_val, epochs=EPOCHS, callbacks=[yawn_checkpoint])

print("✅ Training completed. Models saved in /models folder.")
