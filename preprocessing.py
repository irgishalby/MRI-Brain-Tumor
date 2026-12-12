"""Preprocessing shared by uploads and samples. Must match the training notebook exactly.

Change the default parameters of preprocess_np here if the notebook changes.
"""
import cv2
import numpy as np

from config import IMG_SIZE


def preprocess_np(img, thresh=20, kernel=15, p_low=1, p_high=99):
    """RGB or gray uint8 image -> IMG_SIZE x IMG_SIZE x 3 float32 in 0-255 (brain cropped, contrast normalized, padded)."""
    img = np.asarray(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img.copy()

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        brain = np.zeros_like(gray)
        cv2.drawContours(brain, [c], -1, 255, thickness=-1)
        gray = np.where(brain > 0, gray, 0).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(c)
        gray = gray[y:y + h, x:x + w]

    g = gray.astype(np.float32)
    vals = g[g > 0]
    if vals.size > 0:
        lo, hi = np.percentile(vals, (p_low, p_high))
        if hi > lo:
            g = np.where(g > 0, np.clip((g - lo) / (hi - lo) * 255.0, 0, 255), 0)

    h, w = g.shape
    s = max(h, w)
    canvas = np.zeros((s, s), np.float32)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
    canvas = cv2.resize(canvas, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.repeat(canvas[..., None], 3, axis=-1).astype(np.float32)
