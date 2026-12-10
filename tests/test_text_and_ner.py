from src.ner import RuleNER, bio_to_spans, spans_to_bio
from src.resources import tok
from src.text_utils import normalize_token

BRIEF = {
    "Je veux aller à Djerba en décembre.": [("Djerba", "LOC"), ("décembre", "DATE")],
    "Find me a hotel in Paris next week.": [("Paris", "LOC"), ("next week", "DATE")],
    "نحب نمشي لجربة في ديسمبر.": [("جربة", "LOC"), ("ديسمبر", "DATE")],
    "Nheb nemchi l Djerba fi décembre.": [("Djerba", "LOC"), ("décembre", "DATE")],
}


def test_normalization():
    assert normalize_token("Décembre") == "decembre"
    assert normalize_token("إسطنبول") == normalize_token("اسطنبول")
    assert normalize_token("جربة") == "جربه"


def test_proclitic_split_offsets():
    toks = tok("لجربة")
    assert toks == [("ل", 0, 1), ("جربة", 1, 5)]


def test_rule_ner_brief_examples_with_exact_offsets():
    ner = RuleNER()
    for text, expected in BRIEF.items():
        ents = ner.predict(text)
        assert [(e["text"], e["label"]) for e in ents] == expected
        for e in ents:
            assert text[e["start"]:e["end"]] == e["text"]


def test_bio_roundtrip():
    text = "Vol de Tunis vers Le Caire du 10 au 15 juillet"
    ents = RuleNER().predict(text)
    toks = tok(text)
    labels, bad = spans_to_bio(toks, ents)
    assert bad == 0
    back = bio_to_spans(text, toks, labels)
    assert [(e["start"], e["end"], e["label"]) for e in back] == [(e["start"], e["end"], e["label"]) for e in ents]
