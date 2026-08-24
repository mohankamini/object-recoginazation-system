import argparse
import cv2
import numpy as np
from PIL import Image
from model_utils import load_model
import os


def load_labels(label_path):
    with open(label_path,'r') as f:
        return [l.strip() for l in f.readlines()]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--size', type=int, default=64)
    args = ap.parse_args()

    model = load_model(args.model)
    labels = load_labels(args.labels)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam')
        exit(1)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((args.size,args.size))
        x = np.array(img)/255.0
        x = np.expand_dims(x,0)
        if model is None:
            text = 'No TF model'
        else:
            preds = model.predict(x)
            idx = int(np.argmax(preds[0]))
            text = labels[idx]
        cv2.putText(frame, text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
        cv2.imshow('infer', frame)
        if cv2.waitKey(1)&0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
