---
title: Brain MRI Tumor Classifier
emoji: 🧠
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# Brain MRI Tumor Classifier

Classifies brain MRI scans into glioma, meningioma, pituitary tumor or no tumor with two Keras models
(a CNN baseline and a fine-tuned DenseNet121), and shows a Grad-CAM heatmap of where the model looked.

Everything runs in your browser (ONNX Runtime Web and OpenCV.js): images are never uploaded.

Academic project. Not a medical device. Not for clinical diagnosis.

Source code, training notebook and details: https://github.com/irgishalby/MRI-Brain-Tumor
