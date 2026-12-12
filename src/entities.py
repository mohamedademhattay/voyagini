"""Extraction d'entités v2 : LOC, DATE, DURATION, BUDGET, TRAVELERS (offsets exacts dans le texte).

- RuleExtractor   : gazetteer + règles de dates de la v1 (src/ner.py : RuleNER), complétés par
                    des règles pour les durées, les montants (budget) et le nombre de voyageurs,
                    en français, anglais, arabe et tunisien ;
- TransformerNER  : encodeur multilingue pré-entraîné fine-tuné en classification de tokens (BIO),
                    entraîné sur les entités du dataset v2 ; il reconnaît des lieux hors dictionnaire ;
- HybridExtractor : règles prioritaires pour les motifs sûrs (montants, voyageurs, durées, dates),
                    complétées par le modèle (surtout les lieux).
Une entité = {text, label, start, end, source} avec text == phrase[start:end].
"""
import re

import numpy as np

from .config import ENTITY_LABELS
from .ner import RuleNER

BIO = ["O"] + [f"{p}-{l}" for l in ENTITY_LABELS for p in ("B", "I")]
B2I = {b: i for i, b in enumerate(BIO)}

NUM = r"(?:\d{1,3}(?:[ \u00a0\u202f.,]\d{3})+|\d+(?:[.,]\d+)?)"
CUR = (r"(?:€|euros?|eur\b|dinars?|dt\b|tnd\b|dollars?|\$|usd\b|livres?|pounds?|£|gbp\b|lires?|lira|"
       r"دينار|دنانير|د\.ت|أورو|اورو|يورو|دولار|جنيه|ليرة|alf|ملاين|مليون)")
BUDGET_RE = re.compile(rf"(?:{CUR}\s?{NUM}|{NUM}\s?(?:k\s?)?{CUR}|\b(?:{NUM})\s?(?:mil+e|alf|آلاف|ألف)\s?{CUR}?)",
                       re.IGNORECASE)
NUMW = (r"(?:\d+|un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix|one|two|three|four|five|six|seven|eight|"
        r"nine|ten|wa7ed|zouz|tlatha|arb3a|5amsa|khamsa|واحد|زوز|اثنين|اثنان|ثلاثة|أربعة|خمسة|ستة)")
PEOPLE = (r"(?:adultes?|personnes?|pers\b|enfants?|bébés?|voyageurs?|passagers?|adults?|people|persons?|kids?|"
          r"children|child|travell?ers?|passengers?|seats?|places?|أشخاص|شخص|أفراد|أطفال|طفل|مسافرين|كبار|صغار|"
          r"ness|sghar|wlad|a?tfel|bnet|im?fe?l)")
TRAVELERS_RE = re.compile(
    rf"(?:\b{NUMW}\s+{PEOPLE}(?:\s+(?:et|and|w|و)\s+{NUMW}\s+{PEOPLE})?"
    r"|\ben famille(?: de \d+)?|\bfamily of \w+|\ben couple\b|\bwith my (?:wife|husband|family|kids)\b"
    r"|\bseule?\b|\balone\b|\bm3a mrati\b|\bm3a 3ayelti\b|مع عائلتي|مع العائلة|مع مرتي|وحدي)",
    re.IGNORECASE)
DUR_UNIT = re.compile(r"jour|nuit|semaine|mois\b|day|night|week\b|weeks|month|أيام|يوم|ليال|ليلة|ليلتين|أسبوع|"
                      r"اسبوع|شهر|iyem|youm|lyeli|lila|jem3a|smana", re.IGNORECASE)
NOT_DURATION = re.compile(r"prochain|next|week-?end|weekend|القادم|الجاي|jeya|هذا|hedha|ce |cette|this|"
                          r"الاثنين|الثلاثاء|الأربعاء|الخميس|الجمعة|السبت|الأحد", re.I)


def _overlaps(a, b):
    return not (a["end"] <= b["start"] or a["start"] >= b["end"])


def _add(out, ent):
    if all(not _overlaps(ent, o) for o in out):
        out.append(ent)


class RuleExtractor:
    name = "Règles + gazetteer (v2)"

    def __init__(self):
        self.v1 = RuleNER()

    def predict(self, text):
        out = []
        for rx, lab in ((BUDGET_RE, "BUDGET"), (TRAVELERS_RE, "TRAVELERS")):
            for m in rx.finditer(text):
                s, e = m.span()
                while e > s and text[e - 1] in " .,": e -= 1  # noqa: E701
                _add(out, {"text": text[s:e], "label": lab, "start": s, "end": e, "source": "rules"})
        for ent in self.v1.predict(text):
            if ent["label"] == "DATE" and DUR_UNIT.search(ent["text"]) and not NOT_DURATION.search(ent["text"]):
                ent = dict(ent, label="DURATION")
            _add(out, ent)
        return sorted(out, key=lambda x: x["start"])


class TransformerNER:
    """Classification de tokens BIO avec un encodeur pré-entraîné (fine-tuning complet, GPU si disponible)."""

    def __init__(self, model_name="intfloat/multilingual-e5-small", max_length=96, epochs=5, lr=5e-5,
                 batch_size=32, seed=42):
        self.model_name, self.max_length, self.epochs, self.lr = model_name, max_length, epochs, lr
        self.batch_size, self.seed = batch_size, seed
        self.name = f"{model_name.split('/')[-1]} fine-tuné (tokens BIO)"

    def _setup(self, src):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from .intent_models import from_cache_first
        self.tok = from_cache_first(AutoTokenizer, src)
        self.model = from_cache_first(AutoModelForTokenClassification, src, num_labels=len(BIO),
                                      id2label=dict(enumerate(BIO)), label2id=B2I).to(self.dev)

    def _encode(self, texts, spans_list=None):
        texts = list(texts)
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_length,
                       return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").numpy().copy()
        # SentencePiece : la position d'un token « ▁Djerba » inclut l'espace qui le précède -> on la retire,
        # sinon le premier token d'une entité ne tombe jamais dans l'entité (bug corrigé, mesuré : F1 0,035).
        for r, text in enumerate(texts):
            for t, (s, e) in enumerate(offsets[r]):
                while s < e and text[s].isspace():
                    s += 1
                offsets[r, t, 0] = s
        labels = None
        if spans_list is not None:
            labels = np.full(offsets.shape[:2], -100, dtype=np.int64)
            for r, spans in enumerate(spans_list):
                seen = set()
                for t, (s, e) in enumerate(offsets[r]):
                    if e <= s:
                        continue  # jeton spécial ou remplissage
                    lab = "O"
                    for k, sp in enumerate(spans):
                        if s >= sp["start"] and e <= sp["end"]:
                            lab = ("I-" if k in seen else "B-") + sp["label"]
                            seen.add(k)
                            break
                    labels[r, t] = B2I[lab]
        return enc, offsets, labels

    def fit(self, texts, spans_list, val_texts=None, val_spans=None, verbose=False):
        self._setup(self.model_name)
        torch = self.torch
        torch.manual_seed(self.seed)
        texts, spans_list = list(texts), list(spans_list)
        self.model.base_model.embeddings.word_embeddings.weight.requires_grad = False  # voir FineTunedEncoder
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=self.lr, weight_decay=0.01)
        steps = self.epochs * ((len(texts) + self.batch_size - 1) // self.batch_size)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
        rng = np.random.default_rng(self.seed)
        self.history, best, best_state = [], -1, None
        for ep in range(self.epochs):
            self.model.train()
            order, losses = rng.permutation(len(texts)), []
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                enc, _, lab = self._encode([texts[j] for j in b], [spans_list[j] for j in b])
                out = self.model(**enc.to(self.dev), labels=torch.tensor(lab, device=self.dev))
                out.loss.backward()
                opt.step(); sched.step(); opt.zero_grad()  # noqa: E702
                losses.append(out.loss.item())
            rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses))}
            if val_texts is not None:
                rec["val_f1"] = span_f1(val_spans, [self.predict(t) for t in val_texts])
                if rec["val_f1"] > best:
                    best, self.best_epoch = rec["val_f1"], ep + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            self.history.append(rec)
            if verbose:
                print(rec, flush=True)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, text):
        if not text.strip():
            return []
        torch = self.torch
        self.model.eval()
        enc, offsets, _ = self._encode([text])
        with torch.no_grad():
            pred = self.model(**enc.to(self.dev)).logits.argmax(-1)[0].cpu().numpy()
        spans, cur = [], None
        for (s, e), p in zip(offsets[0], pred):
            if e <= s:
                continue
            lab = BIO[p]
            if lab == "O":
                cur = None
                continue
            kind, typ = lab.split("-", 1)
            gap = text[cur["end"]:s] if cur else ""
            if cur and cur["label"] == typ and kind == "I" and len(gap) <= 1:
                cur["end"] = int(e)
            else:
                cur = {"label": typ, "start": int(s), "end": int(e)}
                spans.append(cur)
        out = []
        for sp in spans:
            s, e = sp["start"], sp["end"]
            while s < e and text[s] in " ": s += 1  # noqa: E701
            while e > s and text[e - 1] in " .,!?؟،": e -= 1  # noqa: E701
            if e > s:
                out.append({"text": text[s:e], "label": sp["label"], "start": s, "end": e, "source": "model"})
        return out

    def save(self, path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)

    @classmethod
    def load(cls, path, **kw):
        obj = cls(**kw)
        obj._setup(str(path))
        obj.model.eval()
        return obj


class HybridExtractor:
    name = "Hybride (règles prioritaires + modèle)"

    def __init__(self, rules, model, rule_labels=("BUDGET", "TRAVELERS", "DURATION", "DATE")):
        self.rules, self.model, self.rule_labels = rules, model, set(rule_labels)

    def predict(self, text):
        out = [e for e in self.rules.predict(text) if e["label"] in self.rule_labels]
        for e in self.model.predict(text) + [e for e in self.rules.predict(text) if e["label"] == "LOC"]:
            _add(out, e)
        return sorted(out, key=lambda x: x["start"])


def span_f1(gold_list, pred_list):
    tp = fp = fn = 0
    for g, p in zip(gold_list, pred_list):
        gs = {(e["start"], e["end"], e["label"]) for e in g}
        ps = {(e["start"], e["end"], e["label"]) for e in p}
        tp += len(gs & ps); fp += len(ps - gs); fn += len(gs - ps)  # noqa: E702
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0
