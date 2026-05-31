# Gesture & Action Recognition

Deep learning notebooks exploring gesture and action recognition with three different architectures — from CNN+RNN baselines to edge-optimized temporal models and Vision Transformers.

---

## Notebooks

| Notebook | Architecture | Task | Highlights |
|---|---|---|---|
| `gesture_recognition_resnet18_lstm.ipynb` | ResNet18 + LSTM + MediaPipe | Gesture recognition | Kafka streaming for real-time inference |
| `gesture_recognition_tcn.ipynb` | Temporal Convolutional Network (TCN) | Gesture recognition | INT8 quantization for edge deployment |
| `action_recognition_twins_svt.ipynb` | Twins-SVT (Vision Transformer) | Action recognition | **91.9% accuracy** on benchmark |

---

## Highlights

- **ResNet18 + LSTM**: Combines CNN spatial features with LSTM temporal modeling; MediaPipe skeleton extraction + Kafka pipeline for streaming inference
- **TCN**: Pure convolutional temporal model with dilated causal convolutions; includes INT8 post-training quantization targeting edge deployment
- **Twins-SVT**: Spatially Separable Vision Transformer with local and global attention; trained from scratch on custom action dataset, **91.9% top-1 accuracy**

---

## Stack

`Python` · `PyTorch` · `MediaPipe` · `OpenCV` · `Kafka` · `Transformers` · `scikit-learn`
