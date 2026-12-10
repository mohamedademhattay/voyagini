"""Modèles basés sur PyTorch / Hugging Face Transformers.

Testé sur GPU NVIDIA RTX 2050 (4 Go) avec torch 2.5 + transformers 4.49 (pip install -r requirements-dl.txt).

Contenu :
- XLMREmbedder      : embeddings de phrase XLM-RoBERTa (moyenne des tokens) -> entrée de l'Isolation Forest (src/embeddings.py).
- XLMRClassifier    : XLM-RoBERTa + tête de classification (fine-tuning) -> langue ou catégorie.
- TorchMLP          : même architecture que le MLP NumPy, en PyTorch (pour comparaison).
"""
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "xlm-roberta-base"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class XLMREmbedder:
    def __init__(self, model_name=MODEL_NAME, max_length=64):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device()).eval()
        self.max_length = max_length

    @torch.no_grad()
    def encode(self, texts, batch_size=32):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tok(list(texts[i:i + batch_size]), padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(device())
            hidden = self.model(**batch).last_hidden_state                 # (B, T, 768)
            mask = batch["attention_mask"].unsqueeze(-1).float()
            emb = (hidden * mask).sum(1) / mask.sum(1)                     # moyenne sur les vrais tokens
            out.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
        return np.vstack(out)


class XLMRClassifier:
    def __init__(self, labels, model_name=MODEL_NAME, max_length=64, freeze_embeddings=True):
        self.labels = list(labels)
        self.l2i = {l: i for i, l in enumerate(self.labels)}
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(self.labels)).to(device())
        self.max_length = max_length
        if freeze_embeddings:
            # La table d'embeddings (250 000 tokens x 768) contient ~192 M des 278 M paramètres.
            # La geler divise par ~3 la mémoire de l'optimiseur : l'entraînement tient sur un GPU de 4 Go.
            for param in self.model.roberta.embeddings.parameters():
                param.requires_grad = False

    def _batches(self, texts, labels=None, batch_size=16, shuffle=False, seed=42):
        idx = np.arange(len(texts))
        if shuffle:
            np.random.default_rng(seed).shuffle(idx)
        for i in range(0, len(idx), batch_size):
            b = idx[i:i + batch_size]
            enc = self.tok([texts[j] for j in b], padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt").to(device())
            if labels is not None:
                enc["labels"] = torch.tensor([self.l2i[labels[j]] for j in b], device=device())
            yield enc

    def fit(self, texts, labels, val_texts=None, val_labels=None, epochs=4, lr=2e-5, batch_size=16, seed=42):
        torch.manual_seed(seed)
        texts, labels = list(texts), list(labels)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
        steps = epochs * ((len(texts) + batch_size - 1) // batch_size)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
        self.history, best, best_state = [], -1, None
        for ep in range(epochs):
            self.model.train()
            for enc in self._batches(texts, labels, batch_size, shuffle=True, seed=seed + ep):
                loss = self.model(**enc).loss
                loss.backward(); opt.step(); sched.step(); opt.zero_grad()
            if val_texts is not None:
                acc = float(np.mean(np.array(self.predict(val_texts)) == np.array(list(val_labels))))
                self.history.append({"epoch": ep + 1, "val_accuracy": acc})
                if acc > best:
                    best = acc
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, texts, batch_size=64):
        self.model.eval()
        preds = []
        for enc in self._batches(list(texts), batch_size=batch_size):
            preds += self.model(**enc).logits.argmax(-1).cpu().tolist()
        return [self.labels[i] for i in preds]

    def save(self, path):
        self.model.save_pretrained(path); self.tok.save_pretrained(path)


class TorchMLP(nn.Module):
    """Équivalent PyTorch du MLP NumPy (entrée TF-IDF dense)."""

    def __init__(self, d_in, n_cat=10, n_sub=23, hidden=256, dropout=0.3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head_cat, self.head_sub = nn.Linear(hidden, n_cat), nn.Linear(hidden, n_sub)

    def forward(self, x):
        h = self.body(x)
        return self.head_cat(h), self.head_sub(h)
