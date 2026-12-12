"""Classification des intentions (taxonomie v2 : 35 intentions, 14 catégories, hors-sujet inclus).

Un seul modèle décide de tout : salutation, réservation, météo... ou hors sujet. Il remplace l'ancien
couple « filtre voyage + classifieur hiérarchique ». Aucune régression logistique.

Représentations (featurizers) :
- TfidfFeatures   : n-grammes de caractères (2-5) + mots (1-2), creux ;
- EncoderFeatures : embedding de phrase d'un encodeur multilingue pré-entraîné GELÉ
                    (moyenne des tokens, L2), ex. intfloat/multilingual-e5-small.
Classifieurs :
- IntentMLP        : MLP écrit à la main en NumPy (rétropropagation, Adam, dropout, early stopping),
                     2 têtes (catégorie + intention) ; l'intention est choisie parmi les enfants
                     de la catégorie prédite (sortie toujours cohérente) ;
- KNNIntent        : k plus proches voisins (cosinus), vote pondéré ;
- FineTunedEncoder : encodeur pré-entraîné + tête de classification, fine-tuné de bout en bout (GPU).
"""
import time

import joblib
import numpy as np

from .config import CATEGORY_LIST, INTENT_LIST, INTENT_TO_CAT, INTENTS
from .features import char_word_tfidf

CAT_IDX = {c: i for i, c in enumerate(CATEGORY_LIST)}
INT_IDX = {s: i for i, s in enumerate(INTENT_LIST)}
MASK = np.zeros((len(CATEGORY_LIST), len(INTENT_LIST)), dtype=bool)
for _c, _d in INTENTS.items():
    for _i in _d:
        MASK[CAT_IDX[_c], INT_IDX[_i]] = True


def from_cache_first(loader, name, **kw):
    """Charge un modèle Hugging Face depuis le cache local d'abord (démarrage rapide, sans réseau),
    et ne le télécharge que s'il est absent."""
    try:
        return loader.from_pretrained(name, local_files_only=True, **kw)
    except OSError:
        return loader.from_pretrained(name, **kw)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def result_from_proba(p_int, p_cat=None):
    """Probabilités (35,) -> dict standard renvoyé par tous les modèles."""
    i = int(np.argmax(p_int))
    top = np.argsort(-p_int)[:3]
    intent = INTENT_LIST[i]
    return {"intent": intent, "category": INTENT_TO_CAT[intent], "confidence": float(p_int[i]),
            "top3": [(INTENT_LIST[j], float(p_int[j])) for j in top],
            "category_confidence": float(p_cat[CAT_IDX[INTENT_TO_CAT[intent]]]) if p_cat is not None else None,
            "p_out_of_scope": float(p_int[INT_IDX["out_of_scope"]])}


# ---------------------------------------------------------------- représentations
class TfidfFeatures:
    name = "TF-IDF car.+mots"
    sparse = True

    def __init__(self, max_char=30_000, max_word=15_000):
        self.max_char, self.max_word = max_char, max_word  # plafond : taille du MLP raisonnable

    def fit(self, texts):
        self.vec = char_word_tfidf(min_df=2, max_char=self.max_char, max_word=self.max_word).fit(list(texts))
        return self

    def transform(self, texts):
        return self.vec.transform(list(texts)).astype(np.float32).tocsr()


class EncoderFeatures:
    """Encodeur de phrases multilingue gelé. Les embeddings sont gardés en mémoire (dict texte -> vecteur)
    pendant l'entraînement ; le réseau n'est pas sauvegardé dans le .joblib (rechargé depuis le cache HF)."""
    sparse = False
    PREFIX = {"intfloat/multilingual-e5-small": "query: ", "intfloat/multilingual-e5-base": "query: "}

    def __init__(self, model_name="intfloat/multilingual-e5-small", max_length=64, batch_size=64, prefix=None):
        self.model_name, self.max_length, self.batch_size = model_name, max_length, batch_size
        self.prefix = self.PREFIX.get(model_name, "") if prefix is None else prefix
        self.name = model_name.split("/")[-1] + " (gelé)"
        self._net, self._cache = None, {}

    def _load(self):
        if self._net is None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            self._torch = torch
            self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._tok = from_cache_first(AutoTokenizer, self.model_name)
            self._net = from_cache_first(AutoModel, self.model_name).to(self._dev).eval()

    def fit(self, texts):
        return self

    def encode(self, texts):
        self._load()
        torch, out, pre = self._torch, [], self.prefix
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                b = self._tok([pre + t for t in texts[i:i + self.batch_size]], padding=True, truncation=True,
                              max_length=self.max_length, return_tensors="pt").to(self._dev)
                h = self._net(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                e = (h * m).sum(1) / m.sum(1)
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.vstack(out).astype(np.float32)

    def transform(self, texts):
        texts = list(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            self._cache.update(zip(missing, self.encode(missing)))
        X = np.stack([self._cache[t] for t in texts])
        if len(self._cache) > 50_000:
            self._cache = {}
        return X

    def __getstate__(self):
        s = self.__dict__.copy()
        for k in ("_net", "_tok", "_torch", "_dev"):
            s.pop(k, None)
        s["_net"], s["_cache"] = None, {}
        return s


# ---------------------------------------------------------------- MLP NumPy (from scratch)
class IntentMLP:
    def __init__(self, features, hidden=256, dropout=0.3, lr=2e-3, weight_decay=1e-5, epochs=60,
                 batch_size=64, patience=6, seed=42):
        self.features = features
        self.hidden, self.dropout, self.lr, self.wd = hidden, dropout, lr, weight_decay
        self.epochs, self.batch_size, self.patience, self.seed = epochs, batch_size, patience, seed
        self.name = f"MLP NumPy from scratch — {getattr(features, 'name', '?')}"

    def _init(self, d):
        rng = np.random.default_rng(self.seed)
        he = lambda fan_in, shape: rng.normal(0, np.sqrt(2.0 / fan_in), shape).astype(np.float32)  # noqa: E731
        nc, ni = len(CATEGORY_LIST), len(INTENT_LIST)
        self.params = {"W1": he(d, (d, self.hidden)), "b1": np.zeros(self.hidden, np.float32),
                       "Wc": he(self.hidden, (self.hidden, nc)), "bc": np.zeros(nc, np.float32),
                       "Wi": he(self.hidden, (self.hidden, ni)), "bi": np.zeros(ni, np.float32)}
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t, self.rng = 0, rng

    def _forward(self, X, train=False):
        p = self.params
        z1 = np.asarray(X @ p["W1"]) + p["b1"]
        h = np.maximum(z1, 0)
        mask = None
        if train and self.dropout > 0:
            mask = (self.rng.random(h.shape) > self.dropout) / (1 - self.dropout)
            h = h * mask
        return z1, h, mask, h @ p["Wc"] + p["bc"], h @ p["Wi"] + p["bi"]

    def _grads(self, X, yc, yi):
        """Perte (entropie croisée des deux têtes) et gradients, calculés à la main."""
        p, n = self.params, X.shape[0]
        z1, h, mask, lc, li = self._forward(X, train=True)
        pc, pi = softmax(lc), softmax(li)
        loss = -np.log(pc[np.arange(n), yc] + 1e-9).mean() - np.log(pi[np.arange(n), yi] + 1e-9).mean()
        dlc = pc.copy(); dlc[np.arange(n), yc] -= 1; dlc /= n  # noqa: E702
        dli = pi.copy(); dli[np.arange(n), yi] -= 1; dli /= n  # noqa: E702
        g = {"Wc": h.T @ dlc, "bc": dlc.sum(0), "Wi": h.T @ dli, "bi": dli.sum(0)}
        dh = dlc @ p["Wc"].T + dli @ p["Wi"].T
        if mask is not None:
            dh = dh * mask
        dz1 = dh * (z1 > 0)
        g["W1"], g["b1"] = np.asarray(X.T @ dz1), dz1.sum(0)
        return loss, g

    def _step(self, X, yc, yi):
        loss, g = self._grads(X, yc, yi)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, w in self.params.items():  # Adam
            gk = g[k] + (self.wd * w if k.startswith("W") else 0)
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk ** 2
            w -= self.lr * (self.m[k] / (1 - b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - b2 ** self.t)) + eps)
        return loss

    @staticmethod
    def _targets(intents):
        return (np.array([CAT_IDX[INTENT_TO_CAT[i]] for i in intents]), np.array([INT_IDX[i] for i in intents]))

    def fit(self, texts, intents, val_texts=None, val_intents=None, verbose=False):
        t0 = time.time()
        self.features.fit(texts)
        X = self.features.transform(texts)
        yc, yi = self._targets(intents)
        self._init(X.shape[1])
        Xv = self.features.transform(val_texts) if val_texts is not None else None
        self.history, best, bad, best_params = [], np.inf, 0, None
        for ep in range(self.epochs):
            order = self.rng.permutation(X.shape[0])
            losses = [self._step(X[order[i:i + self.batch_size]], yc[order[i:i + self.batch_size]],
                                 yi[order[i:i + self.batch_size]]) for i in range(0, len(order), self.batch_size)]
            rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses))}
            if Xv is not None:
                pc, pi = self._proba(Xv)
                vc, vi = self._targets(val_intents)
                n = len(vi)
                rec["val_loss"] = float(-np.log(pc[np.arange(n), vc] + 1e-9).mean()
                                        - np.log(pi[np.arange(n), vi] + 1e-9).mean())
                rec["val_accuracy"] = float((pi.argmax(1) == vi).mean())
                if rec["val_loss"] < best - 1e-6:  # early stopping sur la perte de validation
                    best, bad, best_params, self.best_epoch = rec["val_loss"], 0, \
                        {k: v.copy() for k, v in self.params.items()}, ep + 1
                else:
                    bad += 1
            self.history.append(rec)
            if verbose:
                print(rec, flush=True)
            if Xv is not None and bad >= self.patience:
                break
        if best_params is not None:
            self.params = best_params
        del self.m, self.v
        self.train_time_s = time.time() - t0
        return self

    def _proba(self, X):
        _, _, _, lc, li = self._forward(X)
        pc = softmax(lc)
        ci = pc.argmax(1)
        pi = softmax(np.where(MASK[ci], li, -np.inf))  # intention parmi les enfants de la catégorie
        return pc, pi

    def predict_proba(self, texts):
        return self._proba(self.features.transform(texts))[1]

    def predict(self, texts):
        return [INTENT_LIST[i] for i in self.predict_proba(texts).argmax(1)]

    def predict_one(self, text):
        pc, pi = self._proba(self.features.transform([text]))
        return result_from_proba(pi[0], pc[0])

    def n_parameters(self):
        return int(sum(v.size for v in self.params.values()))

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


# ---------------------------------------------------------------- k plus proches voisins
class KNNIntent:
    def __init__(self, features, k=10):
        self.features, self.k = features, k
        self.name = f"k-NN cosinus (k={k}) — {features.name}"

    def fit(self, texts, intents, **_):
        self.features.fit(texts)
        self.X = self.features.transform(texts)
        self.y = np.array([INT_IDX[i] for i in intents])
        return self

    def predict_proba(self, texts):
        S = self.features.transform(texts) @ self.X.T
        S = S.toarray() if hasattr(S, "toarray") else S
        idx = np.argpartition(-S, self.k, axis=1)[:, :self.k]
        P = np.zeros((S.shape[0], len(INTENT_LIST)), np.float32)
        for r in range(S.shape[0]):
            np.add.at(P[r], self.y[idx[r]], np.maximum(S[r, idx[r]], 0) + 1e-6)
        return P / P.sum(1, keepdims=True)

    def predict(self, texts):
        return [INTENT_LIST[i] for i in self.predict_proba(texts).argmax(1)]

    def predict_one(self, text):
        return result_from_proba(self.predict_proba([text])[0])

    def save(self, path):
        joblib.dump(self, path)


# ---------------------------------------------------------------- encodeur fine-tuné
class FineTunedEncoder:
    """Encodeur pré-entraîné + tête de classification, fine-tuné de bout en bout. Sauvegardé au format
    Hugging Face (dossier) ; meilleure époque choisie sur la perte de validation."""

    def __init__(self, model_name="intfloat/multilingual-e5-small", max_length=64, epochs=6, lr=5e-5,
                 batch_size=32, seed=42, freeze_word_embeddings=True, labels=None, class_weight=None):
        # labels : liste des classes (par défaut les 35 intentions) ; class_weight : poids par classe dans la
        # perte (classes rares, ex. le hors voyage du filtre binaire)
        self.labels, self.class_weight = (list(labels) if labels else None), class_weight
        self.model_name, self.max_length, self.epochs, self.lr = model_name, max_length, epochs, lr
        # La matrice des embeddings de mots (250 000 x 384 = 96 M des 118 M de paramètres) est gelée :
        # mesuré sur RTX 2050 (4 Go), la mettre à jour avec Adam prenait ~18 min par époque.
        self.freeze_word_embeddings = freeze_word_embeddings
        self.batch_size, self.seed = batch_size, seed
        self.name = f"{model_name.split('/')[-1]} fine-tuné"
        self.prefix = EncoderFeatures.PREFIX.get(model_name, "")

    def _setup(self, path=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        src = path or self.model_name
        if self.labels is None and path is not None:  # étiquettes relues dans la config sauvegardée
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(path)
            self.labels = [cfg.id2label[i] for i in range(cfg.num_labels)]
        self.labels = self.labels or list(INTENT_LIST)
        self.idx = {l: i for i, l in enumerate(self.labels)}
        self.tok = from_cache_first(AutoTokenizer, src)
        self.model = from_cache_first(AutoModelForSequenceClassification, src, num_labels=len(self.labels),
                                      id2label=dict(enumerate(self.labels)), label2id=self.idx).to(self.dev)

    def _enc(self, texts):
        return self.tok([self.prefix + t for t in texts], padding=True, truncation=True,
                        max_length=self.max_length, return_tensors="pt").to(self.dev)

    def fit(self, texts, intents, val_texts=None, val_intents=None, verbose=False):
        t0 = time.time()
        self._setup()
        torch = self.torch
        torch.manual_seed(self.seed)
        texts, y = list(texts), np.array([self.idx[i] for i in intents])
        loss_fn = None
        if self.class_weight:
            w = torch.tensor([float(self.class_weight.get(l, 1.0)) for l in self.labels], device=self.dev)
            loss_fn = torch.nn.CrossEntropyLoss(weight=w)
        if self.freeze_word_embeddings:
            self.model.base_model.embeddings.word_embeddings.weight.requires_grad = False
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.lr, weight_decay=0.01)
        steps = self.epochs * ((len(texts) + self.batch_size - 1) // self.batch_size)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, s / max(1, int(0.06 * steps))) * max(0.0, 1 - s / steps))
        rng = np.random.default_rng(self.seed)
        self.history, best, best_state = [], np.inf, None
        for ep in range(self.epochs):
            self.model.train()
            order, losses = rng.permutation(len(texts)), []
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                yb = torch.tensor(y[b], device=self.dev)
                if loss_fn is None:
                    loss = self.model(**self._enc([texts[j] for j in b]), labels=yb).loss
                else:
                    loss = loss_fn(self.model(**self._enc([texts[j] for j in b])).logits, yb)
                loss.backward()
                opt.step(); sched.step(); opt.zero_grad()  # noqa: E702
                losses.append(loss.item())
            rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses))}
            if val_texts is not None:
                P = self.predict_proba(val_texts)
                yv = np.array([self.idx[i] for i in val_intents])
                rec["val_loss"] = float(-np.log(P[np.arange(len(yv)), yv] + 1e-9).mean())
                rec["val_accuracy"] = float((P.argmax(1) == yv).mean())
                if rec["val_loss"] < best:
                    best, self.best_epoch = rec["val_loss"], ep + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            self.history.append(rec)
            if verbose:
                print(rec, flush=True)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.train_time_s = time.time() - t0
        return self

    def embed(self, texts, batch_size=128):
        """Représentation interne de l'encodeur FINE-TUNÉ (sortie « pooler » qui alimente la tête de
        classification) : sert de représentation à l'Isolation Forest du module de filtrage."""
        torch, texts, out = self.torch, list(texts), []
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                h = self.model.base_model(**self._enc(texts[i:i + batch_size]))
                v = h.pooler_output if getattr(h, "pooler_output", None) is not None else h.last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.vstack(out).astype(np.float32)

    def predict_proba(self, texts, batch_size=128):
        torch, texts, out = self.torch, list(texts), []
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                out.append(torch.softmax(self.model(**self._enc(texts[i:i + batch_size])).logits, -1).cpu().numpy())
        return np.vstack(out)

    def predict(self, texts):
        return [self.labels[i] for i in self.predict_proba(texts).argmax(1)]

    def predict_one(self, text):
        return result_from_proba(self.predict_proba([text])[0])

    def save(self, path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    @classmethod
    def load(cls, path, **kw):
        obj = cls(**kw)
        obj._setup(str(path))
        obj.model.eval()
        return obj
