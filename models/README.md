# Model files

Put the trained files here. The app finds them at startup; no code changes needed.

```
models/
├── cnn_baseline.keras
├── densenet121_finetuned.keras
└── model_info.json        # {"class_names": [...], "img_size": 224, "input_range": [0, 255]}
```

- Missing file = that model runs in **demo mode** (fake predictions, badge shown in the UI).
- Both models take 224×224×3 float32, pixels 0–255, already passed through `preprocessing.preprocess_np`
  (brain crop, contrast normalization, pad, resize). Normalization is inside the models.
- Class order: `["glioma", "meningioma", "notumor", "pituitary"]`.
- The DenseNet model has a Lambda layer that stores `preprocess_input` by name only, so plain loading fails
  with "Could not locate function 'preprocess_input'". `inference.py` loads it like this:
  ```python
  from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
  tf.keras.models.load_model(path, safe_mode=False, custom_objects={"preprocess_input": densenet_preprocess})
  ```
  The CNN loads normally (safe mode on).
- Both files were saved with Keras 3.15.1; `requirements.txt` pins `keras==3.15.1` and `tensorflow-cpu==2.22.*`.
- Use the **same TensorFlow/Keras version** in `requirements.txt` as the one used for training.
  A version mismatch is the most common reason a `.keras` file fails to load.
- The files are tracked with Git LFS (`.gitattributes`). Run `git lfs install` once before committing them.
