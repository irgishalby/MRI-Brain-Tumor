"""Run preprocess_np on a few images and save a before | after grid, to compare with the notebook (cell "Crop, Resize & Normalize").

Usage: python check_preprocessing.py [image ...] [--out preprocess_check.png]
Default: one glioma, one pituitary and one no-tumor sample.
"""
import sys

import numpy as np
from PIL import Image

from config import IMG_SIZE
from preprocessing import preprocess_np

args = sys.argv[1:]
dst = "preprocess_check.png"
if "--out" in args:
    i = args.index("--out")
    dst = args[i + 1]
    del args[i:i + 2]
srcs = args or ["samples/glioma_axial.jpg", "samples/pituitary_sagittal.jpg", "samples/notumor_coronal.jpg"]

gap = 8
grid = Image.new("RGB", (IMG_SIZE * 2 + gap, len(srcs) * (IMG_SIZE + gap) - gap), "white")
for row, src in enumerate(srcs):
    rgb = np.asarray(Image.open(src).convert("RGB"))  # same path as uploads: Pillow -> RGB -> preprocess_np
    out = preprocess_np(rgb)

    assert out.shape == (IMG_SIZE, IMG_SIZE, 3) and out.dtype == np.float32, (out.shape, out.dtype)
    assert 0 <= out.min() and out.max() <= 255 + 1e-3, (out.min(), out.max())  # INTER_AREA float rounding, as in the notebook
    assert np.array_equal(out[..., 0], out[..., 2]), "channels should be identical copies"

    before = Image.fromarray(rgb)
    before.thumbnail((IMG_SIZE, IMG_SIZE))  # keep aspect: shows what the crop and pad changed
    y = row * (IMG_SIZE + gap)
    grid.paste(before, ((IMG_SIZE - before.width) // 2, y + (IMG_SIZE - before.height) // 2))
    grid.paste(Image.fromarray(out.astype(np.uint8)), (IMG_SIZE + gap, y))
    print(f"{src}: {rgb.shape} -> {out.shape} {out.dtype}, range {out.min():.1f}-{out.max():.1f}, "
          f"mean {out.mean():.2f}, brain pixels {np.count_nonzero(out[..., 0]) / IMG_SIZE**2:.1%}")
grid.save(dst)
print(f"saved before | after grid to {dst}")
