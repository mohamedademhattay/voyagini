"""RAG (Retrieval-Augmented Generation) : la base documentaire alimente les réponses de Voyagini.

1. Documents   : data/kb/**/*.md (en-tête : title, source, url, licence, type, retrieved).
2. Découpage   : par section Markdown, puis par paragraphes regroupés (~120 mots, recouvrement d'un paragraphe).
3. Embeddings  : intfloat/multilingual-e5-small (préfixe « passage: » / « query: »), vecteurs L2.
4. Stockage    : matrice NumPy + métadonnées JSON (data/kb/index.npz, data/kb/index_meta.json).
   Pourquoi pas FAISS ni ChromaDB : mesuré sur 1 053 segments (evaluation/rag_eval.py), NumPy 0,24 ms et
   FAISS 0,03 ms par recherche, mêmes résultats ; les deux sont négligeables face à l'encodage de la
   question (~9 ms). FAISS n'est utile qu'à très grande échelle ; ChromaDB ajoute une base et des dépendances.
5. Recherche   : cosinus, top-k, limitée au guide de la destination quand elle est connue. Un seuil de
   score seul ne distingue pas les questions sans réponse (mesuré : 0/5 rejetées) ; la règle retenue
   (src/responder.py) : destination sans guide dans la base -> « je n'ai pas cette information ».
6. Génération  : le LLM reçoit les extraits numérotés et doit citer ses sources [1], [2]...
"""
import json
import re

import numpy as np

from .config import KB_DIR

INDEX = KB_DIR / "index.npz"
META = KB_DIR / "index_meta.json"
MODEL = "intfloat/multilingual-e5-small"
MIN_SCORE = 0.795  # choisi sur la moitié « tune » des questions (evaluation/rag_eval.py) ; filtre le bruit
# Recherche déjà restreinte au bon périmètre (guide de la destination, documents de l'agence) : seuil plus bas,
# sinon les questions en arabe sur des documents français (scores plus faibles) n'obtiennent aucun extrait.
MIN_SCORE_RESTRICTED = 0.75


# Tunisien (graphie arabe) -> arabe standard, appliqué à la QUESTION avant la recherche : l'encodeur e5
# comprend l'arabe standard mais mal le dialecte (mesuré : 0/4 questions tunisiennes trouvées sans cette étape).
TN_TO_MSA = {
    "شنوة": "ماذا", "شنوا": "ماذا", "شنية": "ما هي", "شنو": "ماذا", "وين": "أين", "فين": "أين", "كيفاش": "كيف",
    "قداش": "كم", "علاش": "لماذا", "وقتاش": "متى", "فما": "هل يوجد", "ماكش": "لست", "نحب": "أريد", "نحبو": "نريد",
    "نمشي": "أذهب", "نمشيو": "نذهب", "نزور": "أزور", "ناكل": "آكل", "ماكلة": "طعام", "نعمل": "أفعل", "نجم": "أستطيع",
    "نبطل": "ألغي", "نبدل": "أغير", "متاع": "", "متاعي": "الخاص بي", "باش": "لكي", "برشا": "كثيرا", "توا": "الآن",
    "سيركوي": "جولة سياحية", "كرهبة": "سيارة", "نكري": "أستأجر", "أوتيل": "فندق", "اوتيل": "فندق", "بلاصة": "مكان",
    "بلايص": "أماكن", "نخلص": "أدفع", "لواج": "سيارة أجرة جماعية", "التران": "القطار", "الكار": "الحافلة",
    "الطيارة": "الطائرة", "طيارة": "طائرة", "نلوج": "أبحث", "ندبر": "أجد", "زادة": "أيضا", "برك": "فقط",
    "الحجز": "الحجز", "فيزا": "تأشيرة", "الفيزا": "التأشيرة", "سوم": "سعر", "رخيص": "رخيص", "غالي": "غال",
}


def normalize_tunisian(query):
    """« شنوة نزور في الحمامات؟ » -> « ماذا أزور في الحمامات؟ » (mots du dialecte remplacés, le reste gardé)."""
    words = query.split()
    out = [TN_TO_MSA.get(w.strip("؟?!.,،"), w) for w in words]
    return " ".join(w for w in out if w)


def read_doc(path):
    text = path.read_text(encoding="utf-8")
    meta = {}
    if text.startswith("---"):
        head, text = text[3:].split("---", 1)
        for line in head.strip().splitlines():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    meta.setdefault("title", path.stem)
    meta["path"] = str(path.relative_to(KB_DIR)).replace("\\", "/")
    return meta, text.strip()


def chunk(text, target_words=120):
    """Sections (titres Markdown) -> blocs de paragraphes d'environ target_words mots, recouvrement d'un paragraphe."""
    chunks = []
    for sec in re.split(r"\n(?=#{1,3} )", text):
        lines = sec.strip().split("\n")
        title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else ""
        paras = [p.strip() for p in "\n".join(lines[1:] if title else lines).split("\n\n") if p.strip()]
        cur = []
        for p in paras:
            cur.append(p)
            if sum(len(x.split()) for x in cur) >= target_words:
                chunks.append((title, "\n".join(cur)))
                cur = cur[-1:] if len(p.split()) < target_words // 2 else []
        if cur and (not chunks or "\n".join(cur) not in chunks[-1][1]):
            chunks.append((title, "\n".join(cur)))
    return chunks


class Encoder:
    def __init__(self, model_name=MODEL):
        from .intent_models import EncoderFeatures
        self.enc = EncoderFeatures(model_name, max_length=256, batch_size=32, prefix="")  # préfixes ajoutés ici

    def passages(self, texts):
        return self._encode(["passage: " + t for t in texts])

    def query(self, text):
        return self._encode(["query: " + text])[0]

    def _encode(self, texts):
        return self.enc.encode(texts)


def build_index(encoder=None):
    encoder = encoder or Encoder()
    meta = []
    for path in sorted(KB_DIR.rglob("*.md")):
        if any(part.startswith("_") for part in path.relative_to(KB_DIR).parts):
            continue  # dossiers désactivés (ex. _desactive/agence_demo)
        dmeta, text = read_doc(path)
        for k, (sec, body) in enumerate(chunk(text)):
            meta.append({**dmeta, "section": sec, "chunk": k, "text": body})
    X = encoder.passages([f"{m['title']} — {m['section']}\n{m['text']}" for m in meta])
    np.savez_compressed(INDEX, vectors=X)
    META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return len(meta)


class Retriever:
    def __init__(self, encoder=None, min_score=MIN_SCORE):
        self.encoder = encoder or Encoder()
        self.X = np.load(INDEX)["vectors"]
        self.meta = json.loads(META.read_text(encoding="utf-8"))
        self.min_score = min_score

    def titles(self):
        return {m["title"] for m in self.meta}

    def search(self, query, k=4, types=None, title=None):
        """title : si la destination est connue et a un guide, la recherche se limite à ce guide
        (plus précis, surtout pour l'arabizi que l'encodeur comprend mal)."""
        q = self.encoder.query(query)
        s = self.X @ q
        keep = np.ones(len(self.meta), dtype=bool)
        if types:
            keep &= np.array([m.get("type") in types for m in self.meta])
        if title and (keep & np.array([m["title"] == title for m in self.meta])).any():
            keep &= np.array([m["title"] == title for m in self.meta])
        s = np.where(keep, s, -1)
        top = np.argsort(-s)[:k]
        threshold = min(self.min_score, MIN_SCORE_RESTRICTED) if (types or title) else self.min_score
        return [dict(self.meta[i], score=float(s[i])) for i in top if s[i] >= threshold]


def context_block(hits):
    """Extraits numérotés à insérer dans le prompt du LLM."""
    lines = []
    for n, h in enumerate(hits, 1):
        src = h.get("source", "")
        if h.get("type") == "agence_demo":
            src += " — CONTENU FICTIF DE DÉMONSTRATION"
        elif h.get("type") == "agence":
            src += " — document officiel de l'agence"
        lines.append(f"[{n}] {h['title']} / {h['section']} (source : {src}{', ' + h['url'] if h.get('url') else ''})"
                     f"\n{h['text'][:900]}")
    return "\n\n".join(lines)


def sources_line(hits):
    seen, out = set(), []
    for n, h in enumerate(hits, 1):
        key = h["title"]
        if key not in seen:
            seen.add(key)
            demo = " (agence de démonstration, fictif)" if h.get("type") == "agence_demo" else ""
            out.append(f"[{n}] {h['title']}{demo}" + (f" — {h['url']}" if h.get("url") else ""))
    return "Sources : " + " ; ".join(out) if out else ""
