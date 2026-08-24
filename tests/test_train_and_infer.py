import os
import tempfile
import shutil
from PIL import Image
import numpy as np
from train import load_images_from_folder


def make_fake_dataset(base_dir):
    os.makedirs(base_dir, exist_ok=True)
    class_names = ['apple','banana']
    for cls in class_names:
        p = os.path.join(base_dir,cls)
        os.makedirs(p, exist_ok=True)
        for i in range(5):
            img = Image.fromarray((np.random.rand(64,64,3)*255).astype('uint8'))
            img.save(os.path.join(p,f'{i}.jpg'))
    return class_names


def test_load_images():
    td = tempfile.mkdtemp()
    try:
        classes = make_fake_dataset(td)
        X,y = load_images_from_folder(td)
        assert X.shape[0] == 10
        assert len(y) == 10
    finally:
        shutil.rmtree(td)
