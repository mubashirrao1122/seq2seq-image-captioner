# Neural Storyteller — Image Captioning with Seq2Seq

An image captioning system built from scratch using a **Seq2Seq architecture** with a pretrained **ResNet-50** encoder and **LSTM** decoder, trained on the **Flickr30k** dataset.

[![Hugging Face Space](https://img.shields.io/badge/🤗%20Demo-Hugging%20Face%20Spaces-blue)](https://huggingface.co/spaces/prospect01/neural-storyteller-captioning)

---

## 🔗 Live Demo

Try the interactive captioning app here:  
👉 **[https://huggingface.co/spaces/prospect01/neural-storyteller-captioning](https://huggingface.co/spaces/prospect01/neural-storyteller-captioning)**

Upload any image, choose between Greedy or Beam Search decoding, and get an AI-generated caption.

---

##  Overview

| Component | Details |
|-----------|---------|
| **Encoder** | ResNet-50 (pretrained on ImageNet) → Linear(2048 → 512) + BatchNorm + ReLU |
| **Decoder** | Embedding(7689, 256) → LSTM(256, 512) → Dropout(0.3) → Linear(512, 7689) |
| **Dataset** | Flickr30k — 31,783 images, 158,914 captions |
| **Vocab Size** | 7,689 (tokens with freq ≥ 5) |
| **Trainable Params** | 8,539,913 |
| **Training** | 25 epochs on Kaggle T4 GPU (~55s/epoch) |
| **Best Val Loss** | 3.0754 (epoch 12) |

---

##  Results

### Quantitative Evaluation (Test Set)

| Metric | Score |
|--------|-------|
| BLEU-4 | 0.1725 |
| Token Precision | 0.4689 |
| Token Recall | 0.4387 |
| Token F1 | 0.4385 |
| METEOR | 0.2179 |
| ROUGE-L F1 | 0.4055 |

### Loss Curve

<!-- TODO: Add your loss_curve.png screenshot from the notebook here -->
<img width="989" height="490" alt="image" src="https://github.com/user-attachments/assets/8037ad1d-7769-4cba-a8fe-61e70069d05e" />

### Caption Examples

<!-- TODO: Add your caption_examples.png screenshot from the notebook here -->
<img width="2489" height="467" alt="image" src="https://github.com/user-attachments/assets/cf0b1311-c200-4e33-8cb5-1a0263984fa9" />


**Sample output:**

| Image | Greedy | Beam Search |
|-------|--------|-------------|
| 1001896054.jpg | a man in a yellow shirt is driving a tractor | a man in a yellow jumpsuit is driving a tractor |

---

##  Architecture

```
Image
  │
  ▼
ResNet-50 (frozen) ──► 2048-d feature vector
  │
  ▼
Encoder: Linear(2048→512) → BatchNorm → ReLU
  │
  ▼
  hidden₀ ──────────────────────────────┐
                                        │
<start> → Embedding → LSTM(256,512) ──► word₁
                       word₁ → LSTM ──► word₂
                       word₂ → LSTM ──► word₃
                              ...       ...
                       wordₙ → LSTM ──► <end>
```

- **Teacher forcing** is used during training
- **Greedy search** and **Beam search** (width=5) are used at inference

---

##  Repository Structure

```
.
├── neural-storyteller-seq2seq.ipynb   # Main notebook (training + evaluation)
├── app.py                             # Standalone Gradio app
├── huggingface_deploy/                # Files deployed to HF Spaces
│   ├── app.py
│   ├── requirements.txt
│   └── README.md
├── assets/                            # Screenshots from notebook results
│   ├── loss_curve.png                 # TODO: Add from notebook
│   └── caption_examples.png           # TODO: Add from notebook
├── requirements.txt                   # Python dependencies
├── .gitignore
└── README.md
```

---

##  Setup & Usage

### Prerequisites

```bash
pip install -r requirements.txt
```

### Training (Kaggle)

1. Upload the notebook to [Kaggle](https://www.kaggle.com/)
2. Add the [Flickr30k dataset](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset)
3. Enable GPU (T4) and Internet access
4. Run all cells — training takes ~23 minutes for 25 epochs

### Local Inference

```bash
# Make sure seq2seq_captioner.pth is in the same directory
python app.py
```

The Gradio app will launch at `http://localhost:7860`.

---

##  Tech Stack

- **PyTorch** — model architecture and training
- **torchvision** — ResNet-50 feature extraction
- **Gradio** — interactive demo UI
- **NLTK** — BLEU, METEOR evaluation
- **Matplotlib** — visualization
- **Hugging Face Spaces** — deployment

---

##  Notebook Walkthrough

| Section | Description |
|---------|-------------|
| **Part 1** | Feature extraction — ResNet-50 → 2048-d vectors cached to pickle |
| **Part 2** | Text preprocessing — cleaning, tokenization, vocabulary (≥5 freq), 80/10/10 split |
| **Part 3** | Seq2Seq model — Encoder (Linear+BN+ReLU) + Decoder (Embedding→LSTM→Linear) |
| **Part 4** | Training (25 epochs, Adam, LR scheduler) + Greedy & Beam Search inference |
| **Deliverable 1** | 5 random test images with GT vs generated captions |
| **Deliverable 2** | Training & validation loss curves |
| **Deliverable 3** | BLEU-4, Precision/Recall/F1, METEOR, ROUGE-L |

---

##  License

This project is for educational purposes as part of a Generative AI course assignment.
