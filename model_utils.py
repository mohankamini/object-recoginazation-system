import os
import numpy as np
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

def build_simple_cnn(input_shape, num_classes):
    if not TF_AVAILABLE:
        raise RuntimeError('TensorFlow not available')
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def save_model(model, path):
    if TF_AVAILABLE:
        model.save(path)
    else:
        # simple numpy placeholder
        with open(path, 'wb') as f:
            f.write(b'NO_TF')

def load_model(path):
    if TF_AVAILABLE:
        return tf.keras.models.load_model(path)
    else:
        return None

