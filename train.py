import argparse
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from model_utils import build_simple_cnn, save_model


def load_images_from_folder(folder, size=(64,64)):
    X = []
    y = []
    for class_name in os.listdir(folder):
        class_path = os.path.join(folder, class_name)
        if not os.path.isdir(class_path):
            continue
        for fname in os.listdir(class_path):
            if not fname.lower().endswith(('.png','.jpg','.jpeg')):
                continue
            path = os.path.join(class_path, fname)
            img = Image.open(path).convert('RGB').resize(size)
            X.append(np.array(img)/255.0)
            y.append(class_name)
    return np.array(X), np.array(y)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output-model', required=True)
    ap.add_argument('--epochs', type=int, default=5)
    args = ap.parse_args()

    X, y = load_images_from_folder(args.data_dir)
    if len(X) == 0:
        print('No images found')
        exit(1)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    num_classes = len(le.classes_)
    X_train, X_val, y_train, y_val = train_test_split(X, y_enc, test_size=0.2, random_state=42)
    model = build_simple_cnn(X.shape[1:], num_classes)
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs)
    os.makedirs(os.path.dirname(args.output_model), exist_ok=True)
    save_model(model, args.output_model)
    # save labels
    with open(os.path.join(os.path.dirname(args.output_model),'labels.txt'),'w') as f:
        for c in le.classes_:
            f.write(c+'\n')
    print('Model saved to', args.output_model)
