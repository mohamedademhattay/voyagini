from src.preprocessing import group_key, load_processed, rule_subcategory


def test_group_key_strips_politeness():
    assert group_key("Bonjour, Que peut-on visiter à Sousse ?") == group_key("Que peut-on visiter à Sousse ?")
    assert group_key("بالله، احكيلي على جربة.") == group_key("احكيلي على جربة.")


def test_subcategory_rules():
    assert rule_subcategory("How much is a plane ticket to Tunis?", "transport") == "flight_price"
    assert rule_subcategory("Famma car wala train men روما l جربة?", "transport") == "train_bus"
    assert rule_subcategory("ما حالة الطقس الآن في سوسة؟", "weather") == "weather_current"


def test_no_leakage_between_splits():
    full, ch = load_processed()
    keys = {s: set(full[full.split == s]["group_key"]) for s in ("train", "validation", "test")}
    assert not keys["train"] & keys["test"]
    assert not keys["train"] & keys["validation"]
    assert not keys["validation"] & keys["test"]
    assert set(full[full.source_type != "synthetic_template"]["split"]) == {"train"}  # enrichissement = train seul


def test_entity_offsets_are_exact():
    full, ch = load_processed()
    for df in (full, ch):
        for q, ents in zip(df["query"], df["entities"]):
            for e in ents:
                assert q[e["start"]:e["end"]] == e["text"]
