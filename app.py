from flask import Flask, render_template, request, jsonify
import base64
import io
from PIL import Image
import numpy as np
import os

from model_utils import load_model

app = Flask(__name__)

# Try to load model and labels from ./out/model.h5 and ./out/labels.txt by default
MODEL_PATH = os.environ.get('MODEL_PATH', 'out/model.h5')
LABELS_PATH = os.environ.get('LABELS_PATH', 'out/labels.txt')

model = None
labels = []
try:
    model = load_model(MODEL_PATH)
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, 'r') as f:
            labels = [l.strip() for l in f.readlines()]
except Exception:
    model = None


def predict_image(img: Image.Image):
    # img: PIL RGB
    img = img.convert('RGB')
    if model is None:
        return 'No model available'
    # determine input size
    try:
        input_shape = model.input_shape
        if input_shape is None:
            size = (64, 64)
        else:
            # input_shape may be (None, H, W, C) or (H,W,C)
            if len(input_shape) == 4:
                _, h, w, _ = input_shape
                size = (w or 64, h or 64)
            elif len(input_shape) == 3:
                h, w, _ = input_shape
                size = (w or 64, h or 64)
            else:
                size = (64, 64)
    except Exception:
        size = (64, 64)
    img = img.resize(size)
    x = np.array(img)/255.0
    x = np.expand_dims(x, 0)
    preds = model.predict(x)
    idx = int(np.argmax(preds[0]))
    if labels and idx < len(labels):
        return labels[idx]
    return str(idx)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json or {}
    img_b64 = data.get('image')
    if not img_b64:
        return jsonify({'error': 'no image provided'}), 400
    # strip prefix if present
    if img_b64.startswith('data:'):
        img_b64 = img_b64.split(',', 1)[1]
    try:
        img_bytes = base64.b64decode(img_b64)
        img = Image.open(io.BytesIO(img_bytes))
    except Exception as e:
        return jsonify({'error': 'invalid image', 'detail': str(e)}), 400
    label = predict_image(img)
    return jsonify({'label': label})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
