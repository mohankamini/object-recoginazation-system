"""Transfer-learning training script using MobileNetV2 (if TensorFlow available).

This script exposes `TF_AVAILABLE` and `train_transfer` for programmatic use.
"""
import os
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    TF_AVAILABLE = True
except Exception:
    tf = None
    TF_AVAILABLE = False

def train_transfer(data_dir, output_model, epochs=2, image_size=224, batch_size=8):
    """Train a transfer-learning model. Returns True on success, False otherwise.
    If TensorFlow is not available the function returns False immediately.
    """
    if not TF_AVAILABLE:
        print('TensorFlow not available; skipping transfer training')
        return False

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)

    base_model = tf.keras.applications.MobileNetV2(input_shape=(image_size, image_size, 3), include_top=False, weights='imagenet')
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(class_names), activation='softmax')(x)
    model = models.Model(inputs, outputs)

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_ds, epochs=epochs)

    os.makedirs(os.path.dirname(output_model) or '.', exist_ok=True)
    model.save(output_model)
    # save labels
    labels_path = os.path.join(os.path.dirname(output_model) or '.', 'labels.txt')
    with open(labels_path, 'w') as f:
        for c in class_names:
            f.write(c + '\n')
    print('Transfer model saved to', output_model)
    return True

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output-model', required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--image-size', type=int, default=224)
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()
    train_transfer(args.data_dir, args.output_model, epochs=args.epochs, image_size=args.image_size, batch_size=args.batch_size)
