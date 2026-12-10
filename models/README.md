# Model files

Put the trained files here. The app finds them at startup; no code changes needed.

```
models/
├── cnn_baseline.keras
├── densenet121_finetuned.keras
└── model_info.json        # {"class_names": [...], "img_size": 224, "input_range": [0, 255]}
```

- Missing file = that model runs in **demo mode** (fake predictions, badge shown in the UI).
- Both models take 224×224×3 RGB, float32, pixels 0–255. Normalization is inside the models.
- Class order: `["glioma", "meningioma", "notumor", "pituitary"]`.
- The DenseNet model has a Lambda layer using `tf.keras.applications.densenet.preprocess_input`;
  `inference.py` loads it with `safe_mode=False` and passes that function in `custom_objects`.
- Use the **same TensorFlow/Keras version** in `requirements.txt` as the one used for training.
  A version mismatch is the most common reason a `.keras` file fails to load.
- The files are tracked with Git LFS (`.gitattributes`). Run `git lfs install` once before committing them.
