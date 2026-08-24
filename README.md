Object Recognition System

This project provides a simple object recognition pipeline:
- `collect_dataset.py` — capture images from a webcam into class folders
- `train.py` — train a classifier (uses TensorFlow if available)
- `infer.py` — run real-time inference from the webcam
- `model_utils.py` — helper to build/save/load model (falls back to a dummy model when TensorFlow is not installed)

See `requirements.txt` for suggested packages.

Quick start:

1. Create dataset using `python collect_dataset.py --output data/mydataset`
2. Train: `python train.py --data-dir data/mydataset --output-model out/model.h5`
3. Run inference: `python infer.py --model out/model.h5 --labels out/labels.txt`
4. Run web UI: `python app.py` then open http://localhost:5000 and click Start to allow webcam access.
