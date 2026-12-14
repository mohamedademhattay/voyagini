"""Construction du dataset v2 : fusion, nettoyage, dédoublonnage, anti-fuite, splits, provenance.

Sources (colonne `source`) :
- llm_generated      : data/v2/llm_raw/*.json (scripts/generate_llm_data.py) ; modèle, style et date dans
                       les colonnes `generator`, `style`, `created` ;
- csv_fourni         : dataset fourni (data/processed/dataset_clean.csv), splits train/validation d'origine
                       conservés ; son split test reste à part (test_v1) et n'entre jamais à l'entraînement ;
- augmentation_v1    : phrases écrites à la main du projet v1 (déjà dans dataset_clean, source_type augmented_*) ;
- filtre_v1_hors_sujet : requêtes hors sujet de data/raw/filter_augmentation.tsv ;
- augmentation_fautes  : copies bruitées (fautes de frappe) d'exemples du train, train uniquement.

Splits :
- test       : styles "test" et "test_hardneg", généré par une autre famille de modèles (Gemini) que le train (gpt-oss) ;
- challenge  : data/v2/challenge_v2.tsv, écrit à la main (jamais ici : seulement utilisé pour l'anti-fuite) ;
- validation : 10 % des appels LLM (un appel entier part dans le même split) + validation du CSV fourni ;
- train      : le reste.
Anti-fuite : tout exemple du train/validation trop proche (cosinus n-grammes de caractères >= 0,9)
d'un exemple du test ou du challenge est retiré. Un texte présent avec deux intentions différentes
est retiré (donnée contradictoire).

    python scripts/build_dataset.py
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (DATA_PROCESSED, DATA_RAW, DATA_V2, ENTITY_LABELS, INTENT_TO_CAT,  # noqa: E402
                        LEGACY_SUB_TO_INTENT, REPORTS_DIR, SEED)
from src.text_utils import ARABIC_CHARS, LATIN_CHARS, normalize_text  # noqa: E402

ARABIC_LANGS = {"ar", "tn_ar"}
DURATION_RE = re.compile(r"\d+|jour|nuit|semaine|day|night|week|أيام|ليال|أسبوع|يوم|iyem|lyeli|jem3a", re.I)
BOOKING_RE = re.compile(r"r[ée]serv|book|حجز|7jez|7ajez|nreservi", re.I)
NEAR_DUP = 0.9
# Correction des étiquettes de langue des données générées (le LLM écrit parfois en français quand on lui
# demande de l'anglais, ou en arabe standard quand on lui demande du tunisien). Règles déterministes,
# appliquées de la même façon à tous les splits ; le nombre de corrections est publié dans le rapport.
FR_WORDS = set("le la les des est pour je une un au aux et du avec nous vous mon ma mes est-ce quel quelle "
               "combien dans sur pas il y a c'est j'ai".split())
EN_WORDS = set("the is to for i a and with my we you of in do does are what how can there any".split())
TN_MARKERS = re.compile(r"نحب|باش|متاع|متع|شنوة|شنوا|شنية|قداش|برشا|برشة|توّا|توا|فما|كيفاش|نجم|نلوج|بالله|"
                        r"عسلامة|يعيشك|لاباس|زادة|ياسر|خويا|علاش|شكون|ديما|نعمل|ماهوش|مش |برك|حكاية|البلان")
MSA_MARKERS = re.compile(r"\bهل\b|أريد|أود|يوجد|ماذا|كيف |التي|الذي|لديكم|يمكنني|أرغب|هناك|سوف|لماذا")


def fix_language(text, lang):
    if lang in ("fr", "en"):
        words = re.findall(r"[a-zà-ÿ'-]+", text.casefold())
        fr, en = sum(w in FR_WORDS for w in words), sum(w in EN_WORDS for w in words)
        if lang == "en" and fr >= 2 and en == 0:
            return "fr"
        if lang == "fr" and en >= 2 and fr == 0:
            return "en"
    elif lang == "ar" and TN_MARKERS.search(text):
        return "tn_ar"
    elif lang == "tn_ar" and not TN_MARKERS.search(text) and MSA_MARKERS.search(text):
        return "ar"
    return lang


# ---------------------------------------------------------------- utilitaires
def clean_text(t):
    return re.sub(r"\s+", " ", str(t)).strip().strip('"').strip()


def dedup_key(t):
    return re.sub(r"[^\w\s]", "", normalize_text(t)).strip()


def script_ok(text, lang):
    ar, la = len(ARABIC_CHARS.findall(text)), len(LATIN_CHARS.findall(text))
    return ar > la if lang in ARABIC_LANGS else la >= ar


def locate(text, ents):
    """Entités {text,label} -> offsets exacts ; les entités introuvables ou qui se chevauchent sont retirées."""
    out, pos = [], {}
    for e in ents or []:
        lab, s = str(e.get("label", "")).upper(), str(e.get("text", "")).strip()
        if lab not in ENTITY_LABELS or not s:
            continue
        i = text.find(s, pos.get(s, 0))
        if i < 0:
            continue
        pos[s] = i + len(s)
        if all(i >= o["end"] or i + len(s) <= o["start"] for o in out):
            out.append({"text": s, "label": lab, "start": i, "end": i + len(s)})
    return sorted(out, key=lambda x: x["start"])


def add_typos(text, ents, rng):
    """Une ou deux fautes de frappe (suppression, inversion, doublement) hors des entités."""
    chars, protected = list(text), set()
    for e in ents:
        protected |= set(range(e["start"], e["end"]))
    idx = [i for i, c in enumerate(chars) if c.isalpha() and i not in protected and 0 < i < len(chars) - 1]
    if len(idx) < 4:
        return None
    for i in sorted(rng.sample(idx, k=min(len(idx) // 15 + 1, 2)), reverse=True):
        op = rng.choice(["drop", "swap", "double"])
        if op == "drop":
            del chars[i]
        elif op == "swap":
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        else:
            chars.insert(i, chars[i])
    noisy = "".join(chars)
    return noisy if noisy != text else None


# ---------------------------------------------------------------- chargement des sources
def load_llm():
    rows = []
    for f in sorted((DATA_V2 / "llm_raw").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for it in d["items"]:
            if not isinstance(it, dict) or not it.get("text"):
                continue
            rows.append({"text": clean_text(it["text"]), "language": d["language"], "intent": d["intent"],
                         "raw_entities": it.get("entities", []), "source": "llm_generated",
                         "generator": f"{d['provider']}:{d['model']}", "style": d["style"],
                         "created": d["created"], "group": f.stem})
    return rows


def load_v1():
    d = pd.read_csv(DATA_PROCESSED / "dataset_clean.csv")
    rows = []
    for r in d.itertuples():
        if r.is_travel == 0:
            intent = "out_of_scope"
        else:
            intent = LEGACY_SUB_TO_INTENT.get(r.subcategory, r.subcategory)
            if intent == "flight_search" and BOOKING_RE.search(r.query):
                intent = "flight_booking"  # « réserver un vol » : la v1 n'avait pas d'intention de réservation
        ents = []
        for e in json.loads(r.entities):
            lab = e["label"]
            if lab == "DATE" and DURATION_RE.search(e["text"]) and not re.search(r"\d{1,2}\s*/", e["text"]):
                lab = "DURATION" if re.search(r"jour|nuit|semaine|day|night|week|أيام|ليال|أسبوع|يوم|iyem|lyeli",
                                              e["text"], re.I) else lab
            ents.append({"text": e["text"], "label": lab})
        src = "csv_fourni" if r.source_type == "synthetic_template" else "augmentation_v1"
        rows.append({"text": clean_text(r.query), "language": r.language, "intent": intent, "raw_entities": ents,
                     "source": src, "generator": "", "style": "", "created": "",
                     "group": f"v1_{r.split}", "v1_split": r.split})
    oos = pd.read_csv(DATA_RAW / "filter_augmentation.tsv", sep="\t")
    for r in oos[oos.is_travel == 0].itertuples():
        rows.append({"text": clean_text(r.query), "language": r.language, "intent": "out_of_scope",
                     "raw_entities": [], "source": "filtre_v1_hors_sujet", "generator": "", "style": "",
                     "created": "", "group": "v1_filter", "v1_split": "train"})
    return rows


# ---------------------------------------------------------------- construction
def main():
    rng = random.Random(SEED)
    report = collections.OrderedDict()
    rows = load_llm() + load_v1()
    report["raw_rows"] = len(rows)
    report["raw_by_source"] = dict(collections.Counter(r["source"] for r in rows))

    # 1. nettoyage
    kept, dropped = [], collections.Counter()
    for r in rows:
        if r["intent"] not in INTENT_TO_CAT:
            dropped["intention_inconnue"] += 1
        elif not 2 <= len(r["text"]) <= 300:
            dropped["longueur"] += 1
        elif not script_ok(r["text"], r["language"]):
            dropped["alphabet_incoherent_avec_langue"] += 1
        else:
            if r["source"] == "llm_generated":
                new = fix_language(r["text"], r["language"])
                if new != r["language"]:
                    dropped[f"langue_corrigee_{r['language']}_vers_{new}"] += 1
                    r["language"] = new
            r["entities"] = locate(r["text"], r["raw_entities"])
            r["entities_dropped"] = len(r["raw_entities"]) - len(r["entities"])
            kept.append(r)
    report["entities_dropped_not_in_text"] = int(sum(r["entities_dropped"] for r in kept))

    # 2. contradictions et doublons exacts (sur le texte normalisé)
    by_key = collections.defaultdict(list)
    for r in kept:
        by_key[dedup_key(r["text"])].append(r)
    uniq = []
    for k, group in by_key.items():
        if not k:
            dropped["texte_vide_apres_normalisation"] += len(group)
            continue
        if len({g["intent"] for g in group}) > 1:
            dropped["contradiction_intentions"] += len(group)
            continue
        # priorité au split le plus protégé : test (style test) > données v1 (split d'origine) > le reste
        group.sort(key=lambda g: (not g["style"].startswith("test"), g["source"] == "llm_generated"))
        uniq.append(group[0])
        dropped["doublon_exact"] += len(group) - 1

    # 3. splits
    for r in uniq:
        if r["style"].startswith("test"):
            r["split"] = "test"
        elif r["source"] != "llm_generated":
            r["split"] = "validation" if r.get("v1_split") == "validation" else (
                "test_v1" if r.get("v1_split") == "test" else "train")
    groups = sorted({r["group"] for r in uniq if r["source"] == "llm_generated" and not r["style"].startswith("test")})
    by_intent = collections.defaultdict(list)
    late = [g for g in groups if any(f"__{x}__" in g for x in ("hard_neg", "hard_pos", "short", "motive_pos", "job_neg", "everyday_neg"))]  # ajoutés après coup : tirage à part, pour ne pas
    for g in groups:                                       # changer le split des exemples déjà existants
        if g not in late:
            by_intent[g.split("__")[1]].append(g)
    val_groups = set()
    for intent, gs in by_intent.items():
        rng.shuffle(gs)
        val_groups |= set(gs[:max(1, round(len(gs) * 0.1))])
    for k, style in enumerate(["hard_neg", "hard_pos", "short", "motive_pos", "job_neg", "everyday_neg"]):  # un tirage indépendant par style ajouté
        gs = [g for g in late if f"__{style}__" in g]
        random.Random(SEED + 1 + k).shuffle(gs)
        val_groups |= set(gs[:max(1, round(len(gs) * 0.15))]) if gs else set()
    for r in uniq:
        if "split" not in r:
            r["split"] = "validation" if r["group"] in val_groups else "train"

    # 4. anti-fuite : train/validation trop proches du test ou du challenge
    challenge = pd.read_csv(DATA_V2 / "challenge_v2.tsv", sep="\t")
    protected = [r["text"] for r in uniq if r["split"] in ("test", "test_v1")] + list(challenge["text"])
    cand = [r for r in uniq if r["split"] in ("train", "validation")]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=normalize_text, sublinear_tf=True)
    vec.fit([r["text"] for r in cand] + protected)
    P = vec.transform(protected)
    sims = np.zeros(len(cand))
    for i in range(0, len(cand), 2000):
        C = vec.transform([r["text"] for r in cand[i:i + 2000]])
        sims[i:i + 2000] = (C @ P.T).max(axis=1).toarray().ravel()
    leak = {id(r) for r, s in zip(cand, sims) if s >= NEAR_DUP}
    dropped["fuite_proche_test_ou_challenge"] = len(leak)
    uniq = [r for r in uniq if id(r) not in leak]

    # 5. quasi-doublons à l'intérieur du train (même intention, cosinus >= 0,95) : on n'en garde qu'un
    train = [r for r in uniq if r["split"] == "train"]
    T = vec.transform([r["text"] for r in train])
    drop_ids = set()
    for intent in {r["intent"] for r in train}:
        idx = [i for i, r in enumerate(train) if r["intent"] == intent]
        S = (T[idx] @ T[idx].T).toarray()
        np.fill_diagonal(S, 0)
        for a in range(len(idx)):
            if idx[a] in drop_ids:
                continue
            for b in np.nonzero(S[a, a + 1:] >= 0.95)[0] + a + 1:
                drop_ids.add(idx[b])
    dropped["quasi_doublon_train"] = len(drop_ids)
    keep_train = {id(train[i]) for i in range(len(train)) if i not in drop_ids}
    uniq = [r for r in uniq if r["split"] != "train" or id(r) in keep_train]

    # 6. augmentation : fautes de frappe (train uniquement, ~15 %)
    aug = []
    for r in [r for r in uniq if r["split"] == "train"]:
        if rng.random() < 0.15:
            noisy = add_typos(r["text"], r["entities"], rng)
            if noisy and dedup_key(noisy) not in by_key:
                n = dict(r, text=noisy, source="augmentation_fautes", group=r["group"] + "_typos")
                n["entities"] = locate(noisy, r["entities"])
                aug.append(n)
    uniq += aug
    report["augmentation_fautes"] = len(aug)

    # 7. réponses de référence (une par intention et par langue), si disponibles
    resp_path = DATA_V2 / "responses.json"
    responses = json.loads(resp_path.read_text(encoding="utf-8")) if resp_path.exists() else {}

    out = pd.DataFrame([{
        "id": f"V2-{i:05d}", "text": r["text"], "language": r["language"], "intent": r["intent"],
        "category": INTENT_TO_CAT[r["intent"]],
        "entities": json.dumps([{k: e[k] for k in ("text", "label", "start", "end")} for e in r["entities"]],
                               ensure_ascii=False),
        "response": responses.get(r["intent"], {}).get(r["language"], ""),
        "split": r["split"], "source": r["source"], "generator": r["generator"], "style": r["style"],
        "created": r["created"], "group": r["group"]} for i, r in enumerate(uniq)])
    out.to_csv(DATA_V2 / "dataset_v2.csv", index=False, encoding="utf-8")
    test = out[(out.split == "test") & (out["style"] == "test")]  # test des intentions ; les pièges (test_hardneg) servent au filtre
    test.assign(entities=[ "|".join(f"{e['label']}:{e['text']}" for e in json.loads(x)) for x in test.entities])[
        ["text", "language", "intent", "entities", "source"]].to_csv(
        DATA_V2 / "test_gen.tsv", sep="\t", index=False, encoding="utf-8")

    # 8. contrôles finaux et rapport
    family = lambda g: g.split(":", 1)[-1].split("-")[0].split("/")[-1]  # noqa: E731  ex. "gemini", "gpt"
    test_fam = {family(g) for g in out[out.split == "test"].generator if g}
    train_fam = {family(g) for g in out[out.split.isin(["train", "validation"])].generator if g}
    assert not test_fam & train_fam, f"famille de LLM commune au train et au test : {test_fam & train_fam}"
    report["generators_train"] = sorted(set(out[out.split.isin(["train", "validation"])].generator) - {""})
    report["generators_test"] = sorted(set(out[out.split == "test"].generator) - {""})
    for a in ("train", "validation"):
        for b in ("test", "test_v1"):
            inter = set(out[out.split == a].text.map(dedup_key)) & set(out[out.split == b].text.map(dedup_key))
            report[f"intersection_{a}_{b}"] = len(inter)
    report["dropped"] = dict(dropped)
    report["final_rows"] = len(out)
    report["by_split"] = out.split.value_counts().to_dict()
    report["by_language"] = out.language.value_counts().to_dict()
    report["by_source"] = out.source.value_counts().to_dict()
    report["by_intent_train"] = out[out.split == "train"].intent.value_counts().to_dict()
    report["by_intent_test"] = out[out.split == "test"].intent.value_counts().to_dict()
    ents = collections.Counter(e["label"] for x in out.entities for e in json.loads(x))
    report["entities_by_label"] = dict(ents)
    report["rows_with_response"] = int((out.response != "").sum())
    (REPORTS_DIR / "v2").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "v2" / "data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("raw_rows", "final_rows", "by_split", "dropped",
                                             "intersection_train_test")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
