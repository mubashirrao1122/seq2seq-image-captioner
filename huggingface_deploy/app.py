"""
🧠 Neural Storyteller — Image Captioning with Seq2Seq
Hugging Face Spaces deployment.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from torchvision import models, transforms
from PIL import Image

# ------------------------------------------------------------------
# Device (HF Spaces free tier = CPU)
# ------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Device: {device}")

# ------------------------------------------------------------------
# Model Architecture (must match training)
# ------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, feature_dim=2048, hidden_size=512):
        super().__init__()
        self.fc = nn.Linear(feature_dim, hidden_size)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()

    def forward(self, features):
        return self.relu(self.bn(self.fc(features)))


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512,
                 num_layers=1, dropout=0.3, pad_idx=0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, captions, hidden, cell):
        embeds = self.dropout(self.embedding(captions))
        output, (hidden, cell) = self.lstm(embeds, (hidden, cell))
        logits = self.fc_out(output)
        return logits, hidden, cell


class Seq2SeqCaptioner(nn.Module):
    def __init__(self, encoder, decoder, num_layers=1):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.num_layers = num_layers

    def forward(self, features, captions):
        enc_out = self.encoder(features)
        hidden = enc_out.unsqueeze(0).repeat(self.num_layers, 1, 1)
        cell = torch.zeros_like(hidden)
        logits, _, _ = self.decoder(captions[:, :-1], hidden, cell)
        return logits


# ------------------------------------------------------------------
# Load checkpoint
# ------------------------------------------------------------------
CKPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "seq2seq_captioner.pth")

checkpoint = torch.load(CKPT_PATH, map_location=device, weights_only=False)
word2idx = checkpoint["word2idx"]
idx2word = checkpoint["idx2word"]
MAX_LEN = checkpoint["max_len"]

enc_cfg = checkpoint["encoder_config"]
dec_cfg = checkpoint["decoder_config"]

PAD_IDX   = word2idx["<pad>"]
START_IDX = word2idx["<start>"]
END_IDX   = word2idx["<end>"]
UNK_TOKEN = "<unk>"

encoder = Encoder(**enc_cfg)
decoder = Decoder(**dec_cfg, pad_idx=PAD_IDX)
model = Seq2SeqCaptioner(encoder, decoder, dec_cfg["num_layers"]).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("✅ Seq2Seq model loaded")

# ------------------------------------------------------------------
# ResNet-50 Feature Extractor
# ------------------------------------------------------------------
resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
resnet = nn.Sequential(*list(resnet.children())[:-1])
resnet = resnet.to(device)
resnet.eval()

infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225))
])
print("✅ ResNet-50 feature extractor loaded")


# ------------------------------------------------------------------
# Inference helpers
# ------------------------------------------------------------------
def extract_features(image: Image.Image):
    img_t = infer_transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = resnet(img_t).view(1, -1).cpu().numpy()[0]
    return feat


def greedy_search(feature, max_len=MAX_LEN):
    with torch.no_grad():
        feat = torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(device)
        enc_out = model.encoder(feat)
        hidden = enc_out.unsqueeze(0).repeat(model.num_layers, 1, 1)
        cell = torch.zeros_like(hidden)

        inp = torch.tensor([[START_IDX]], device=device)
        words = []
        for _ in range(max_len):
            logits, hidden, cell = model.decoder(inp, hidden, cell)
            pred = logits.argmax(dim=-1)
            token_id = pred.item()
            if token_id == END_IDX:
                break
            words.append(idx2word.get(token_id, UNK_TOKEN))
            inp = pred
    return " ".join(words)


def beam_search(feature, beam_width=5, max_len=MAX_LEN):
    with torch.no_grad():
        feat = torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(device)
        enc_out = model.encoder(feat)
        hidden = enc_out.unsqueeze(0).repeat(model.num_layers, 1, 1)
        cell = torch.zeros_like(hidden)

        beams = [(0.0, [START_IDX], hidden, cell)]
        completed = []

        for _ in range(max_len):
            new_beams = []
            for score, seq, h, c in beams:
                inp = torch.tensor([[seq[-1]]], device=device)
                logits, h_new, c_new = model.decoder(inp, h, c)
                log_probs = F.log_softmax(logits.squeeze(1), dim=-1)
                topk_probs, topk_ids = log_probs.topk(beam_width)

                for k in range(beam_width):
                    tok = topk_ids[0, k].item()
                    prob = topk_probs[0, k].item()
                    new_seq = seq + [tok]
                    new_score = score + prob
                    if tok == END_IDX:
                        completed.append((new_score / len(new_seq), new_seq))
                    else:
                        new_beams.append((new_score, new_seq, h_new, c_new))

            new_beams.sort(key=lambda x: x[0], reverse=True)
            beams = new_beams[:beam_width]
            if len(completed) >= beam_width:
                break

        if completed:
            completed.sort(key=lambda x: x[0], reverse=True)
            best_seq = completed[0][1]
        else:
            best_seq = beams[0][1]

        words = [idx2word.get(t, UNK_TOKEN) for t in best_seq
                 if t not in (START_IDX, END_IDX, PAD_IDX)]
    return " ".join(words)


# ------------------------------------------------------------------
# Gradio App (using Blocks API for compatibility)
# ------------------------------------------------------------------
def predict_caption(image, method):
    if image is None:
        return "Please upload an image."
    img = Image.fromarray(image).convert("RGB")
    feat = extract_features(img)
    if "Greedy" in method:
        return greedy_search(feat)
    else:
        return beam_search(feat, beam_width=5)


with gr.Blocks(title="Neural Storyteller — Image Captioning") as demo:
    gr.Markdown("# 🧠 Neural Storyteller — Image Captioning with Seq2Seq")
    gr.Markdown(
        "Upload any image and the model will generate a natural language caption "
        "using a **ResNet-50 encoder** and **LSTM decoder** trained on **Flickr30k**."
    )

    with gr.Row():
        with gr.Column():
            img_input = gr.Image(label="Upload an Image")
            method_input = gr.Radio(
                choices=["Greedy Search", "Beam Search (width=5)"],
                value="Beam Search (width=5)",
                label="Decoding Strategy",
            )
            btn = gr.Button("Generate Caption", variant="primary")
        with gr.Column():
            output = gr.Textbox(label="Generated Caption", lines=3)

    btn.click(fn=predict_caption, inputs=[img_input, method_input], outputs=output)
    img_input.change(fn=predict_caption, inputs=[img_input, method_input], outputs=output)

    gr.Markdown(
        "### Model Details\n"
        "- **Encoder**: ResNet-50 (2048-d) → Linear → 512-d\n"
        "- **Decoder**: LSTM (512 hidden, 256 embed)\n"
        "- **Dataset**: Flickr30k (31,783 images, 158K captions)\n"
        "- **Metrics**: BLEU-4 ≈ 0.17, METEOR ≈ 0.22, ROUGE-L ≈ 0.41"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
