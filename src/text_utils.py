"""Normalisation de texte multilingue et tokenisation avec positions (offsets).

Pourquoi ce module ?
- L'arabe s'écrit avec des variantes (أ/إ/آ/ا, ة/ه, ى/ي, diacritiques, tatweel ـ).
- Le français a des accents (décembre / decembre) et des élisions (l'hôtel).
- Le NER a besoin de la position exacte (start, end) de chaque mot dans le texte original.
"""
import re
import unicodedata

ARABIC_DIACRITICS = re.compile(r"[ً-ْٰ]")
TATWEEL = "ـ"
ARABIC_CHARS = re.compile(r"[؀-ۿ]")
LATIN_CHARS = re.compile(r"[A-Za-zÀ-ÿ]")

# 1) élisions françaises (l' d' j' qu' ...) ; 2) mots (avec tirets/apostrophes internes) ; 3) ponctuation
TOKEN_RE = re.compile(r"(?:[ldjmnstc]|qu)['’](?=\w)|\w+(?:[-'’]\w+)*|[^\w\s]", re.IGNORECASE)

ARABIC_PROCLITICS = ("و", "ف", "ب", "ل", "ك")


def normalize_arabic(text: str) -> str:
    text = ARABIC_DIACRITICS.sub("", text).replace(TATWEEL, "")
    text = re.sub("[أإآٱ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    return text


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize_token(token: str) -> str:
    """Forme normalisée d'un mot, utilisée pour les dictionnaires (gazetteer)."""
    t = token.replace("’", "'")
    if ARABIC_CHARS.search(t):
        return normalize_arabic(t)
    return strip_accents(t).casefold()


def normalize_text(text: str) -> str:
    """Normalisation légère d'une phrase complète (pour les vectoriseurs)."""
    text = unicodedata.normalize("NFC", str(text)).replace("’", "'")
    text = normalize_arabic(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def script_of(text: str) -> str:
    ar = len(ARABIC_CHARS.findall(text))
    la = len(LATIN_CHARS.findall(text))
    if ar and la:
        return "mixed" if min(ar, la) / max(ar, la) > 0.15 else ("arabic" if ar > la else "latin")
    if ar:
        return "arabic"
    if la:
        return "latin"
    return "other"


def tokenize(text: str, split_vocab=None):
    """Découpe le texte en tokens [(token, start, end)].

    split_vocab : ensemble de formes normalisées (lieux/dates en arabe). Si un mot arabe
    commence par un proclitique (و ف ب ل ك) et que le reste est dans ce vocabulaire,
    on le coupe en deux : "لجربة" -> "ل" + "جربة". Cela permet d'extraire "جربة" avec
    ses offsets exacts.
    """
    tokens = []
    for m in TOKEN_RE.finditer(text):
        tok, start, end = m.group(), m.start(), m.end()
        if split_vocab and ARABIC_CHARS.search(tok) and len(tok) >= 4:
            norm = normalize_token(tok)
            if norm not in split_vocab and tok[0] in ARABIC_PROCLITICS:
                cut = 0
                if normalize_token(tok[1:]) in split_vocab:
                    cut = 1  # لجربة -> ل + جربة
                elif tok.startswith("لل") and "ال" + normalize_token(tok[2:]) in split_vocab:
                    cut = 1  # للحمامات -> ل + لحمامات (l'article "ال" est absorbé)
                elif tok[1] in ARABIC_PROCLITICS and normalize_token(tok[2:]) in split_vocab:
                    cut = 2  # وبسوسة -> وب + سوسة
                if cut:
                    tokens.append((tok[:cut], start, start + cut))
                    tokens.append((tok[cut:], start + cut, end))
                    continue
        tokens.append((tok, start, end))
    return tokens
