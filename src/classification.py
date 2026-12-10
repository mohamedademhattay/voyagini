"""MODULE 3 — Classification hiérarchique : catégorie (10) puis sous-catégorie (23).

Hiérarchie :  requête voyage -> catégorie -> sous-catégorie (uniquement parmi les enfants
de la catégorie prédite, ce qui garantit une sortie cohérente).

Modèles exécutés ici :
- MLPFromScratch  : réseau de neurones écrit en NumPy (aucune librairie de deep learning).
    entrée TF-IDF -> couche cachée ReLU (256) -> dropout -> 2 têtes softmax
    (tête catégorie + tête sous-catégorie, apprentissage multi-tâche).
    Rétropropagation codée à la main, optimiseur Adam, early stopping sur la validation.
- HierarchicalLR  : baseline classique (régression logistique), utile comme référence.

Préparé mais NON exécuté ici : XLM-RoBERTa fine-tuné (scripts/train_xlmr.py --task category)
et une version PyTorch du même MLP (src/transformer_models.py).
"""
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .config import CATEGORIES, HIERARCHY, SUBCATEGORIES
from .features import char_word_tfidf
from .ner import mask_entities

CAT_IDX = {c: i for i, c in enumerate(CATEGORIES)}
SUB_IDX = {s: i for i, s in enumerate(SUBCATEGORIES)}
# masque [catégorie, sous-catégorie] : 1 si la sous-catégorie appartient à la catégorie
MASK = np.zeros((len(CATEGORIES), len(SUBCATEGORIES)), dtype=bool)
for c, subs in HIERARCHY.items():
    for s in subs:
        MASK[CAT_IDX[c], SUB_IDX[s]] = True


def prepare_texts(texts, mask=False):
    texts = list(texts)
    return [mask_entities(t) for t in texts] if mask else texts


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLPFromScratch:
    name = "MLP from scratch (NumPy)"

    def __init__(self, hidden=256, dropout=0.3, lr=2e-3, weight_decay=1e-5, epochs=80,
                 batch_size=32, patience=10, seed=42, mask_entities=False):
        self.hidden, self.dropout, self.lr, self.wd = hidden, dropout, lr, weight_decay
        self.epochs, self.batch_size, self.patience, self.seed = epochs, batch_size, patience, seed
        self.mask_entities = mask_entities  # True : lieux et dates remplacés par <LOC> / <DATE>

    def _prep(self, texts):
        return prepare_texts(texts, getattr(self, "mask_entities", False))

    # ---- paramètres
    def _init(self, d):
        rng = np.random.default_rng(self.seed)
        he = lambda fan_in, shape: rng.normal(0, np.sqrt(2.0 / fan_in), shape).astype(np.float32)
        self.params = {
            "W1": he(d, (d, self.hidden)), "b1": np.zeros(self.hidden, np.float32),
            "Wc": he(self.hidden, (self.hidden, len(CATEGORIES))), "bc": np.zeros(len(CATEGORIES), np.float32),
            "Ws": he(self.hidden, (self.hidden, len(SUBCATEGORIES))), "bs": np.zeros(len(SUBCATEGORIES), np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0
        self.rng = rng

    # ---- propagation avant
    def _forward(self, X, train=False):
        p = self.params
        z1 = np.asarray(X @ p["W1"]) + p["b1"]
        h = np.maximum(z1, 0)
        mask = None
        if train and self.dropout > 0:
            mask = (self.rng.random(h.shape) > self.dropout) / (1 - self.dropout)
            h = h * mask
        return z1, h, mask, h @ p["Wc"] + p["bc"], h @ p["Ws"] + p["bs"]

    # ---- une itération : rétropropagation + Adam
    def _step(self, X, yc, ys):
        p, n = self.params, X.shape[0]
        z1, h, mask, lc, ls = self._forward(X, train=True)
        pc, ps = softmax(lc), softmax(ls)
        loss = -np.log(pc[np.arange(n), yc] + 1e-9).mean() - np.log(ps[np.arange(n), ys] + 1e-9).mean()
        dlc = pc.copy(); dlc[np.arange(n), yc] -= 1; dlc /= n      # dL/dlogits (softmax + entropie croisée)
        dls = ps.copy(); dls[np.arange(n), ys] -= 1; dls /= n
        g = {"Wc": h.T @ dlc, "bc": dlc.sum(0), "Ws": h.T @ dls, "bs": dls.sum(0)}
        dh = dlc @ p["Wc"].T + dls @ p["Ws"].T
        if mask is not None:
            dh = dh * mask
        dz1 = dh * (z1 > 0)                                          # dérivée de ReLU
        g["W1"] = np.asarray(X.T @ dz1)
        g["b1"] = dz1.sum(0)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in p:                                                  # Adam
            gk = g[k] + (self.wd * p[k] if k.startswith("W") else 0)
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk ** 2
            mh, vh = self.m[k] / (1 - b1 ** self.t), self.v[k] / (1 - b2 ** self.t)
            p[k] -= self.lr * mh / (np.sqrt(vh) + eps)
        return loss

    def fit(self, texts, cats, subs, val_texts=None, val_cats=None, val_subs=None, verbose=False):
        self.vec = char_word_tfidf(min_df=1)
        X = self.vec.fit_transform(self._prep(texts)).astype(np.float32).tocsr()
        yc = np.array([CAT_IDX[c] for c in cats]); ys = np.array([SUB_IDX[s] for s in subs])
        self._init(X.shape[1])
        self.history, best, bad, best_params = [], -np.inf, 0, None
        t0 = time.time()
        for ep in range(self.epochs):
            order = self.rng.permutation(X.shape[0]); losses = []
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                losses.append(self._step(X[b], yc[b], ys[b]))
            rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses))}
            if val_texts is not None:
                pc, ps = self.predict(val_texts)
                rec["val_cat_f1"] = f1_score(val_cats, pc, average="macro")
                rec["val_sub_f1"] = f1_score(val_subs, ps, average="macro")
                rec["val_loss"] = self.loss(val_texts, val_cats, val_subs)
                score = -rec["val_loss"]  # early stopping sur la loss de validation
                if score > best + 1e-6:
                    best, bad, best_params = score, 0, {k: v.copy() for k, v in self.params.items()}
                    self.best_epoch = ep + 1
                else:
                    bad += 1
            self.history.append(rec)
            if verbose:
                print(rec)
            if val_texts is not None and bad >= self.patience:
                break
        if best_params is not None:
            self.params = best_params
        self.train_time_s = time.time() - t0
        del self.m, self.v  # inutile pour l'inférence ; allège le modèle sauvegardé
        return self

    def loss(self, texts, cats, subs):
        pc, ls = self.predict_proba(texts)
        ps = softmax(ls)
        yc = np.array([CAT_IDX[c] for c in cats]); ys = np.array([SUB_IDX[s] for s in subs])
        n = len(yc)
        return float(-np.log(pc[np.arange(n), yc] + 1e-9).mean() - np.log(ps[np.arange(n), ys] + 1e-9).mean())

    def predict_proba(self, texts):
        X = self.vec.transform(self._prep(texts)).astype(np.float32)
        _, _, _, lc, ls = self._forward(X)
        return softmax(lc), ls

    def predict(self, texts):
        pc, ls = self.predict_proba(texts)
        ci = pc.argmax(1)
        ls = np.where(MASK[ci], ls, -np.inf)  # hiérarchie : seulement les enfants de la catégorie
        return [CATEGORIES[i] for i in ci], [SUBCATEGORIES[i] for i in ls.argmax(1)]

    def predict_one(self, text):
        pc, ls = self.predict_proba([text])
        ci = int(pc[0].argmax())
        ps = softmax(np.where(MASK[ci], ls, -np.inf))
        si = int(ps[0].argmax())
        return {"category": CATEGORIES[ci], "category_confidence": float(pc[0, ci]),
                "subcategory": SUBCATEGORIES[si], "subcategory_confidence": float(ps[0, si]),
                "category_scores": {c: float(pc[0, i]) for i, c in enumerate(CATEGORIES)}}

    def n_parameters(self):
        return int(sum(v.size for v in self.params.values()))

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


class HierarchicalLR:
    """Baseline : LogReg catégorie + une LogReg sous-catégorie par catégorie."""
    name = "Régression logistique hiérarchique"

    def __init__(self, mask_entities=False):
        self.mask_entities = mask_entities  # True : lieux et dates remplacés par <LOC> / <DATE>

    def _prep(self, texts):
        return prepare_texts(texts, getattr(self, "mask_entities", False))

    def fit(self, texts, cats, subs, **_):
        texts, cats, subs = self._prep(texts), np.array(cats), np.array(subs)
        self.vec = char_word_tfidf()
        X = self.vec.fit_transform(texts)
        self.cat_clf = LogisticRegression(C=10, max_iter=5000).fit(X, cats)
        self.sub_clf = {}
        for c in CATEGORIES:
            idx = np.where(cats == c)[0]
            labels = set(subs[idx])
            self.sub_clf[c] = (LogisticRegression(C=10, max_iter=5000).fit(X[idx], subs[idx])
                               if len(labels) > 1 else list(labels)[0])
        return self

    def predict(self, texts):
        X = self.vec.transform(self._prep(texts))
        cats = self.cat_clf.predict(X)
        subs = [(m if isinstance(m, str) else m.predict(X[i])[0]) for i, m in enumerate(self.sub_clf[c] for c in cats)]
        return list(cats), subs

    def predict_one(self, text):
        X = self.vec.transform(self._prep([text]))
        pc = self.cat_clf.predict_proba(X)[0]
        ci = int(pc.argmax()); cat = self.cat_clf.classes_[ci]
        m = self.sub_clf[cat]
        if isinstance(m, str):
            sub, sconf = m, 1.0
        else:
            ps = m.predict_proba(X)[0]; sub, sconf = m.classes_[int(ps.argmax())], float(ps.max())
        return {"category": cat, "category_confidence": float(pc[ci]), "subcategory": sub,
                "subcategory_confidence": sconf}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
