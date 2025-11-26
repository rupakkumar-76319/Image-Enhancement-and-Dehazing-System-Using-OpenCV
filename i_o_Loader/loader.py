import cv2
import os

def load_image(filename):
    path = os.path.join("input", filename)
    image = cv2.imread(path)

    if image is None:
        raise FileNotFoundError(f"Image not found: {path}")

    return image
