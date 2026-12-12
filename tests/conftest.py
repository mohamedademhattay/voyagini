import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Les modèles fine-tunés (~470 Mo chacun) ne sont pas dans git : ils se recréent avec scripts/train_nlu.py et
# scripts/train_travel_filter.py. Sans eux (ex. intégration continue GitHub), les tests qui chargent le vrai
# pipeline sont ignorés proprement ; tous les autres tournent.
V2 = ROOT / "models" / "v2"
MODELS_READY = not os.environ.get("VOYAGINI_SANS_MODELES") and all((V2 / d / "model.safetensors").exists() for d in ("intent_ft_e5", "ner_e5", "travel_binary"))
NEEDS_MODELS = {"test_llm_voyagini.py", "test_streamlit_app_smoke.py"}
NEEDS_MODELS_TESTS = {"test_voyagini_injects_real_hotels"}


def pytest_collection_modifyitems(config, items):
    if MODELS_READY:
        return
    skip = pytest.mark.skip(reason="modèles fine-tunés absents (non versionnés) : voir README, « Reproduire »")
    for item in items:
        if item.path.name in NEEDS_MODELS or item.name in NEEDS_MODELS_TESTS:
            item.add_marker(skip)
