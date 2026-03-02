import numpy as np
import cv2
from PIL import Image
from sklearn.cluster import KMeans


def extract_colors(image: Image.Image) -> str:

    img = np.array(image.convert("RGB"))
    img = cv2.resize(img, (150, 150))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    saturation = hsv[:, :, 1]
    mask = saturation > 40   

    filtered = img[mask]

    if len(filtered) < 50:
        return "Neutral"

    kmeans = KMeans(n_clusters=3, n_init=10)
    kmeans.fit(filtered)

    counts = np.bincount(kmeans.labels_)
    dominant = kmeans.cluster_centers_[counts.argmax()]

    r, g, b = dominant

    return rgb_to_name(r, g, b)


def rgb_to_name(r, g, b):

    if r > 200 and g > 200 and b > 200:
        return "White"
    if r < 50 and g < 50 and b < 50:
        return "Black"

    if r > g and r > b:
        return "Red"
    if g > r and g > b:
        return "Green"
    if b > r and b > g:
        return "Blue"

    if r > 150 and g > 100:
        return "Brown"

    if r > 150 and b > 150:
        return "Purple"

    if r > 200 and g > 150:
        return "Yellow"

    return "Neutral"