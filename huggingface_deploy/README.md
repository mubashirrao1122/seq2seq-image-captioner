---
title: Neural Storyteller
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "3.50.2"
python_version: "3.10"
app_file: app.py
pinned: false
---

# 🧠 Neural Storyteller — Image Captioning with Seq2Seq

Upload any image and the model generates a natural language caption using a **ResNet-50 encoder** and **LSTM decoder** trained on **Flickr30k**.

## Model Architecture
| Component | Details |
|-----------|---------|
| **Encoder** | ResNet-50 → Linear(2048 → 512) + BatchNorm + ReLU |
| **Decoder** | Embedding(256) → LSTM(512) → Linear → vocab_size |
| **Dataset** | Flickr30k (31,783 images, 158K captions) |

## Metrics (Test Set)
| Metric | Score |
|--------|-------|
| BLEU-4 | 0.1725 |
| METEOR | 0.2179 |
| ROUGE-L | 0.4055 |
| Token F1 | 0.4385 |

## How to Use
1. Upload any image
2. Choose decoding strategy (Greedy or Beam Search)
3. Get your caption!
