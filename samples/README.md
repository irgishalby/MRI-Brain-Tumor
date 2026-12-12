# External sample images

Example cases on the Predict page come from this folder. Use MRI images from **outside** the
training dataset (Kaggle, masoudnickparvar), so visitors see how the model generalizes.

## Add a sample

1. Copy the image here (JPG, PNG or WebP), e.g. `glioma_1.jpg`.
2. Add an entry to `samples.json`:

```json
[
  {
    "case_id": "glioma-1",
    "case_name": "Exophytic brainstem glioma",
    "filename": "glioma_1_axial.jpg",
    "true_label": "glioma",
    "view": "axial",
    "sequence": "T1C+",
    "source": "Radiopaedia.org",
    "author": "Dr Jane Doe",
    "license": "CC BY-NC-SA 3.0",
    "source_url": "https://radiopaedia.org/cases/...",
    "known_limitation": false
  }
]
```

- Images with the same `case_id` are one patient: one click loads all of them (max 3).
- `case_name` is shown on the case card (e.g. the Radiopaedia case title); without it the class name is used.
- `view`: `axial`, `coronal` or `sagittal`. `sequence`: e.g. `T1C+`, `T2`, `FLAIR`.
- `known_limitation: true` puts the case in the "Known limitations" panel: an honest example of
  where the model fails. Add a `caption` (one sentence on what goes wrong); it is shown under the case.
- `in_dataset: true` marks images from the Kaggle test split (held out, but same source as training).
- Values starting with `TODO` are hidden from visitors, so placeholders never show up in the UI.

`true_label` must be one of `glioma`, `meningioma`, `notumor`, `pituitary`.
If the list is empty (or files are missing) the sample section is hidden.

## Licensing

- Only use images whose license allows redistribution (e.g. CC BY, CC BY-SA, CC BY-NC-SA for a
  non-commercial portfolio). Check the license of each image, not only the website.
- Always fill `source`, `author`, `license` and `source_url`; they are shown under each card as credit.
- Never use images that could identify a patient (names, dates, faces in 3D renders).
- Medical images from hospitals or friends are **not** OK without explicit written consent.
