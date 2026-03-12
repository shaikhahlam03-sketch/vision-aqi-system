import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset path
data_dir = "dataset/train"

# Image generator
datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(
    data_dir,
    target_size=(128,128),
    batch_size=2,
    class_mode="categorical"
)

# CNN Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128,128,3)),

    tf.keras.layers.Conv2D(32,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64,activation='relu'),
    tf.keras.layers.Dense(4,activation='softmax')   # 4 AQI classes
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Starting training...")

model.fit(train_data, epochs=5)

model.save("aqi_model.h5")

print("Training completed and model saved.")