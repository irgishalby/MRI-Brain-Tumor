# External sample images

Sample cards on the Predict page come from this folder. Use MRI images from **outside** the
training dataset (Kaggle, masoudnickparvar), so visitors see how the model generalizes.

## Add a sample

1. Copy the image here (JPG or PNG), e.g. `glioma_1.jpg`.
2. Add an entry to `samples.json`:

```json
[
  {
    "filename": "glioma_1.jpg",
    "true_label": "glioma",
    "source": "Radiopaedia, case 12345",
    "license": "CC BY-NC-SA 3.0",
    "source_url": "https://radiopaedia.org/cases/..."
  }
]
```

`true_label` must be one of `glioma`, `meningioma`, `notumor`, `pituitary`.
If the list is empty (or files are missing) the sample section is hidden.

## Licensing

- Only use images whose license allows redistribution (e.g. CC BY, CC BY-SA, CC BY-NC-SA for a
  non-commercial portfolio). Check the license of each image, not only the website.
- Always fill `source`, `license` and `source_url`; they are shown under each card as credit.
- Never use images that could identify a patient (names, dates, faces in 3D renders).
- Medical images from hospitals or friends are **not** OK without explicit written consent.
