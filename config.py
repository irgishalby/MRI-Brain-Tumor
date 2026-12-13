"""Tunable constants. Edit here; no other file needs to change.

Preprocessing parameters (threshold, kernel, percentiles) live as defaults of
preprocessing.preprocess_np, so they always match the training notebook in one place.
"""

IMG_SIZE = 224  # model input is IMG_SIZE x IMG_SIZE x 3, float32, 0-255
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]  # index order of the softmax output
NO_TUMOR = "notumor"

# Triage rule (Predict page): flag if ANY image has a tumor-class probability >= TUMOR_PROB_THRESHOLD,
# or if the combined top confidence is below MIN_CONFIDENCE.
TUMOR_PROB_THRESHOLD = 0.50
MIN_CONFIDENCE = 0.70

# Grad-CAM target layers (as in the notebook). None = auto-detect the last Conv2D layer (CNN: conv2d_6, 28x28x256).
GRADCAM_LAYERS = {
    "densenet": "relu",  # final feature map, 7x7x1024: best overall
    "cnn": None,
}
# "Detail mode": sharper layer, sometimes pinpoints the tumor but more scattered on other images.
GRADCAM_DETAIL_LAYERS = {
    "densenet": "conv4_block24_concat",  # 14x14x1024
}
HEATMAP_ALPHA = 0.4  # weight of the jet heatmap over the preprocessed image

# Reliability check: share of Grad-CAM heat inside the brain interior.
BRAIN_ERODE_PX = 12  # erode the head mask by this many pixels (25x25 kernel) to drop skull and scalp
SURFACE_PX = 22  # explain.js: brain within this many pixels of the brain edge counts as 'brain surface'
RELIABILITY_THRESHOLD = 0.50  # below this, warn; a random heatmap scores ~0.45

MAX_IMAGES = 3  # images per patient on the Predict page
MAX_UPLOAD_MB = 10
RECENT_MAX = 5  # "Recent predictions" strip length
