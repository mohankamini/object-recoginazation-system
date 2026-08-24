import argparse
import cv2
import os

def collect(output_dir, class_name, count, delay):
    os.makedirs(os.path.join(output_dir, class_name), exist_ok=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam')
        return
    collected = 0
    print('Press SPACE to capture, ESC to quit')
    while collected < count:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow('frame', frame)
        k = cv2.waitKey(1)
        if k%256 == 27:
            break
        elif k%256 == 32:
            fname = os.path.join(output_dir, class_name, f'{collected:04d}.jpg')
            cv2.imwrite(fname, frame)
            collected += 1
            print('Saved', fname)
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--class', dest='class_name', required=True)
    ap.add_argument('--count', type=int, default=50)
    ap.add_argument('--delay', type=float, default=0.1)
    args = ap.parse_args()
    collect(args.output, args.class_name, args.count, args.delay)
