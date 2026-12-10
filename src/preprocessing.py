"""Chargement, vérification, nettoyage et enrichissement du dataset.

Étapes (toutes tracées dans reports/data_report.json) :
1. Chargement du CSV brut et contrôles (valeurs manquantes, doublons, distributions).
2. Vérification des sous-catégories : le CSV contient des textes identiques avec des
   sous-catégories différentes. On ré-étiquette par règles lisibles (mots-clés) et on garde
   l'étiquette d'origine dans `subcategory_orig`.
3. Anti-fuite : les textes identiques ou quasi identiques (même texte sans "Bonjour,",
   "Please,", "بالله،" ...) sont regroupés et placés dans UN SEUL split
   (priorité test > validation > train, pour garder le test le plus grand possible).
4. Enrichissement du TRAIN uniquement (jamais validation/test) : phrases écrites à la main +
   translittération des villes en graphie latine pour le dialecte tunisien latin.
5. Construction des entités NER avec offsets exacts.
"""
import json
import re

import pandas as pd

from . import config
from .ner import RuleNER, find_gold_spans
from .text_utils import normalize_text

POLITE_PREFIX = re.compile(r"^(bonjour|please|billehi|من فضلك|بالله)\s*[,،]\s*", re.IGNORECASE)

SUBCAT_RULES = {
    # catégorie : liste ordonnée (sous-catégorie, regex) ; la dernière est la valeur par défaut
    "transport": [
        ("airport_transfer", r"aeroport|aéroport|airport|مطار|matar"),
        ("train_bus", r"\bbus\b|\btrain\b|حافله|قطار|تران|\bcar wala\b|louage|لواج"),
        ("flight_price", r"billet|ticket|تذكره|combien|how much|بقداش|b9add?ech|كم سعر"),
        ("flight_search", r".*"),
    ],
    "accommodation": [
        ("hotel_amenities", r"wi-fi|wifi|واي فاي|الانترنت|piscine|pool|parking|موقف|بيسين|بلاصه|animaux"),
        ("hotel_price", r"prix|price|سعر|بقداش|b9add?ech|ثمن|combien|how much"),
        ("hotel_search", r".*"),
    ],
    "weather": [
        ("weather_current", r"actuellement|right now|الان|توه|\btaw\b|en ce moment"),
        ("weather_forecast", r".*"),
    ],
    "currency": [
        ("currency_conversion", r"convert|حول|7awel|\d+"),
        ("exchange_rate", r".*"),
    ],
    "activities": [
        ("museum_attraction", r"musee|musée|museum|متاحف|musees|historique|historical|اثريه|اثار|athar"),
        ("tourist_activities", r".*"),
    ],
    "destination": [
        ("destination_recommendation", r"destination|وجهه|suggest|conseill|where should|اين|وين|\bwin\b|اقترح"),
        ("destination_info", r".*"),
    ],
    "documents": [
        ("visa_requirements", r"visa|تاشيره|فيزا"),
        ("travel_documents", r".*"),
    ],
    "food": [
        ("restaurant_search", r"restaurant|resto|مطعم|ريستو"),
        ("local_food", r".*"),
    ],
    "car_rental": [
        ("car_rental_price", r"prix|price|cost|coûte|coute|تكلفه|بقداش|b9add?ech|\bكم\b|سعر|tarif"),
        ("car_rental_search", r".*"),
    ],
    "travel_planning": [
        ("trip_budget", r"budget|ميزانيه"),
        ("itinerary", r".*"),
    ],
}

TRANSLIT = {"جربة": "Djerba", "سوسة": "Sousse", "توزر": "Tozeur", "الحمامات": "Hammamet",
            "تونس": "Tunis", "باريس": "Paris", "روما": "Roma", "اسطنبول": "Istanbul", "إسطنبول": "Istanbul"}


def rule_subcategory(query, category):
    if category not in SUBCAT_RULES:
        return "general_non_travel"
    text = normalize_text(query)
    for sub, pattern in SUBCAT_RULES[category]:
        if re.search(pattern, text):
            return sub
    raise ValueError(category)


def group_key(query):
    """Clé anti-fuite : texte normalisé sans formule de politesse ni ponctuation."""
    q = POLITE_PREFIX.sub("", str(query).strip())
    return re.sub(r"[^\w\s]", "", normalize_text(q)).strip()


def template_key(query, entities):
    """Remplace les entités par <LOC>/<DATE> : sert à mesurer le recouvrement de templates."""
    q = str(query)
    for e in sorted(entities, key=lambda x: -x["start"]):
        q = q[:e["start"]] + f"<{e['label']}>" + q[e["end"]:]
    return group_key(q)


def load_raw():
    df = pd.read_csv(config.RAW_CSV, encoding="utf-8-sig")
    df["query"] = df["query"].astype(str).str.strip()
    return df


def load_tsv(path, source_type):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    df["is_travel"] = df["is_travel"].astype(int)
    df["source_type"] = source_type
    return df


def raw_audit(df):
    g = df.groupby("query")
    t = df[df.is_travel == 1]
    loc_in = t.apply(lambda r: str(r["locations"]) in r["query"], axis=1)
    date_in = t.apply(lambda r: str(r["dates"]) in r["query"], axis=1)
    return {
        "n_rows": int(len(df)),
        "n_unique_queries": int(df["query"].nunique()),
        "n_exact_duplicate_rows": int(df.duplicated("query").sum()),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "missing_explained": "locations/dates vides = les 150 requêtes hors voyage (normal)",
        "texts_in_several_splits": int((g["split"].nunique() > 1).sum()),
        "rows_affected_by_cross_split_leak": int(df[df["query"].isin(g["split"].nunique()[lambda s: s > 1].index)].shape[0]),
        "texts_with_conflicting_subcategory": int((g["subcategory"].nunique() > 1).sum()),
        "texts_with_conflicting_category": int((g["category"].nunique() > 1).sum()),
        "texts_with_conflicting_language": int((g["language"].nunique() > 1).sum()),
        "weak_location_found_in_text_pct": round(100 * loc_in.mean(), 1),
        "weak_date_found_in_text_pct": round(100 * date_in.mean(), 1),
        "distribution_language": df["language"].value_counts().to_dict(),
        "distribution_is_travel": {str(k): int(v) for k, v in df["is_travel"].value_counts().items()},
        "distribution_category": df["category"].value_counts().to_dict(),
        "distribution_subcategory": df["subcategory"].value_counts().to_dict(),
        "distribution_split": df["split"].value_counts().to_dict(),
    }


def clean_original(df):
    df = df.copy()
    df["subcategory_orig"] = df["subcategory"]
    df["subcategory"] = [rule_subcategory(q, c) for q, c in zip(df["query"], df["category"])]
    df["group_key"] = df["query"].map(group_key)
    priority = {"test": 0, "validation": 1, "train": 2}
    best = df.assign(p=df["split"].map(priority)).groupby("group_key")["p"].min()
    inv = {v: k for k, v in priority.items()}
    df["split_orig"] = df["split"]
    df["split"] = df["group_key"].map(best).map(inv)
    before = len(df)
    df = df.drop_duplicates("query").reset_index(drop=True)
    stats = {
        "subcategory_relabel_changed_rows": int((df["subcategory"] != df["subcategory_orig"]).sum()),
        "rows_after_exact_dedup": int(len(df)),
        "rows_removed_as_exact_duplicates": int(before - len(df)),
        "rows_moved_to_other_split": int((df["split"] != df["split_orig"]).sum()),
    }
    return df, stats


def build_entities(df, mode):
    """mode='rules' : entités construites par règles (données d'origine, annotations faibles).
    mode='gold'  : entités annotées à la main (colonnes locations/dates = surfaces exactes)."""
    rules = RuleNER()
    ents, missing = [], []
    for _, r in df.iterrows():
        if mode == "rules":
            e = [{k: x[k] for k in ("text", "label", "start", "end")} for x in rules.predict(r["query"])] if r["is_travel"] == 1 else []
        else:
            e1, m1 = find_gold_spans(r["query"], r.get("locations", ""), "LOC")
            e2, m2 = find_gold_spans(r["query"], r.get("dates", ""), "DATE")
            e = sorted(e1 + e2, key=lambda x: x["start"])
            missing += m1 + m2
        ents.append(e)
    df = df.copy()
    df["entities"] = [json.dumps(e, ensure_ascii=False) for e in ents]
    return df, missing


def verify_weak_annotations(df):
    """Compare les entités reconstruites avec les colonnes faibles locations/dates du CSV."""
    t = df[(df.is_travel == 1) & (df.source_type == "synthetic_template")]
    res = {"rows": int(len(t)), "weak_loc_present_in_text": 0, "weak_loc_recovered": 0,
           "weak_loc_absent_from_text": 0, "weak_date_present_in_text": 0, "weak_date_recovered": 0,
           "weak_date_absent_from_text": 0, "rows_with_2plus_locations": 0, "rows_with_date_entity": 0}
    for _, r in t.iterrows():
        ents = json.loads(r["entities"])
        locs = [e["text"] for e in ents if e["label"] == "LOC"]
        dates = [e["text"] for e in ents if e["label"] == "DATE"]
        res["rows_with_2plus_locations"] += len(locs) >= 2
        res["rows_with_date_entity"] += bool(dates)
        for col, found, key in (("locations", locs, "loc"), ("dates", dates, "date")):
            w = str(r[col])
            if w in r["query"]:
                res[f"weak_{key}_present_in_text"] += 1
                res[f"weak_{key}_recovered"] += any(w in f for f in found)
            else:
                res[f"weak_{key}_absent_from_text"] += 1
    return res


def transliteration_augment(train):
    rows = []
    for _, r in train[(train.language == "tn_lat") & (train.is_travel == 1)].iterrows():
        q = r["query"]
        for ar, la in TRANSLIT.items():
            q = re.sub(rf"(?<!\w){ar}(?!\w)", la, q)
        if q != r["query"]:
            nr = r.copy()
            nr["query"], nr["source_type"] = q, "augmented_translit"
            nr["query_id"] = r["query_id"] + "_TL"
            rows.append(nr)
    return pd.DataFrame(rows)


def prepare(save=True):
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    report = {"raw_audit": raw_audit(raw)}

    df, stats = clean_original(raw)
    report["cleaning"] = stats
    df, _ = build_entities(df, "rules")
    report["weak_annotation_check"] = verify_weak_annotations(df)

    # --- enrichissement (train uniquement)
    manual = load_tsv(config.AUGMENT_TSV, "augmented_manual")
    manual["split"] = "train"
    manual["query_id"] = [f"AUG{i:04d}" for i in range(len(manual))]
    manual, miss_m = build_entities(manual, "gold")
    translit = transliteration_augment(df[df.split == "train"])
    translit, _ = build_entities(translit, "rules")
    for extra in (manual, translit):
        extra["subcategory_orig"] = extra["subcategory"]
        extra["split_orig"] = "train"
        extra["group_key"] = extra["query"].map(group_key)
    # on écarte tout texte enrichi dont la clé existe déjà en validation/test (anti-fuite)
    heldout_keys = set(df[df.split != "train"]["group_key"])
    aug = pd.concat([manual, translit], ignore_index=True)
    n_aug_before = len(aug)
    aug = aug[~aug["group_key"].isin(heldout_keys) & ~aug["query"].isin(df["query"])].drop_duplicates("query")
    report["augmentation"] = {"manual_rows": int(len(manual)), "translit_rows": int(len(translit)),
                              "dropped_for_leakage_or_duplicate": int(n_aug_before - len(aug)),
                              "gold_surfaces_not_found": miss_m}

    cols = ["query_id", "query", "language", "is_travel", "category", "subcategory", "subcategory_orig",
            "split", "split_orig", "source_type", "group_key", "entities"]
    full = pd.concat([df[cols], aug[cols]], ignore_index=True)
    full["template_key"] = [template_key(q, json.loads(e)) for q, e in zip(full["query"], full["entities"])]

    # --- contrôle anti-fuite final
    keys = {s: set(full[full.split == s]["group_key"]) for s in ("train", "validation", "test")}
    report["leakage_check"] = {
        "train∩validation": len(keys["train"] & keys["validation"]),
        "train∩test": len(keys["train"] & keys["test"]),
        "validation∩test": len(keys["validation"] & keys["test"]),
    }
    tmpl_train = set(full[full.split == "train"]["template_key"])
    test = full[full.split == "test"]
    report["template_overlap_test_in_train_pct"] = round(100 * test["template_key"].isin(tmpl_train).mean(), 1)
    report["final_distribution"] = {
        "split": full["split"].value_counts().to_dict(),
        "split_x_is_travel": {f"{a}|{b}": int(v) for (a, b), v in full.groupby(["split", "is_travel"]).size().items()},
        "source_type": full["source_type"].value_counts().to_dict(),
        "category_train": full[full.split == "train"]["category"].value_counts().to_dict(),
        "subcategory_all": full["subcategory"].value_counts().to_dict(),
    }

    challenge = load_tsv(config.CHALLENGE_TSV, "challenge_manual")
    challenge, miss_c = build_entities(challenge, "gold")
    challenge["split"] = "challenge"
    challenge["query_id"] = [f"CHL{i:03d}" for i in range(len(challenge))]
    report["challenge"] = {"rows": int(len(challenge)), "travel": int(challenge.is_travel.sum()),
                           "with_category_label": int((challenge.category != "").sum()),
                           "gold_surfaces_not_found": miss_c}

    if save:
        full.to_csv(config.DATA_PROCESSED / "dataset_clean.csv", index=False)
        challenge.to_csv(config.DATA_PROCESSED / "challenge_set.csv", index=False)
        with open(config.REPORTS_DIR / "data_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        for split in ("train", "validation", "test"):  # format JSONL compatible spaCy
            with open(config.DATA_PROCESSED / f"ner_{split}.jsonl", "w", encoding="utf-8") as f:
                for _, r in full[(full.split == split) & (full.is_travel == 1)].iterrows():
                    ents = [[e["start"], e["end"], e["label"]] for e in json.loads(r["entities"])]
                    f.write(json.dumps({"text": r["query"], "entities": ents}, ensure_ascii=False) + "\n")
    return full, challenge, report


def load_processed():
    full = pd.read_csv(config.DATA_PROCESSED / "dataset_clean.csv", keep_default_na=False)
    ch = pd.read_csv(config.DATA_PROCESSED / "challenge_set.csv", keep_default_na=False)
    for d in (full, ch):
        d["is_travel"] = d["is_travel"].astype(int)
        d["entities"] = d["entities"].map(json.loads)
    return full, ch
