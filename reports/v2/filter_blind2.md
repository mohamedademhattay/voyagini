Mesure UNIQUE du test aveugle n° 2 avec les modèles réentraînés le 13/12 (non retenus, voir docs/RAPPORT_FINAL.md).

Voyages acceptés / hors voyage rejetés (et F1 macro quand les deux classes sont présentes).

| Jeu | EN SERVICE : binaire + IF + règle | binaire + intentions + règle | binaire OU IF + règle | binaire seul | ancien filtre (11/12, intentions seules) |
|---|---|---|---|---|---|
| aveugle_2 | voyage 88% / hors 72% · F1 0.805 | voyage 88% / hors 61% · F1 0.750 | voyage 79% / hors 82% · F1 0.803 | voyage 88% / hors 71% · F1 0.799 | voyage 99% / hors 37% · F1 0.665 |
| aveugle_2 · ar | voyage 100% / hors 60% · F1 0.542 | voyage 100% / hors 40% · F1 0.411 | voyage 0% / hors 70% · F1 0.389 | voyage 100% / hors 60% · F1 0.542 | voyage 100% / hors 20% · F1 0.267 |
| aveugle_2 · ar_ma | voyage 85% / hors 56% · F1 0.709 | voyage 80% / hors 22% · F1 0.505 | voyage 75% / hors 56% · F1 0.648 | voyage 85% / hors 56% · F1 0.709 | voyage 100% / hors 11% · F1 0.517 |
| aveugle_2 · en | voyage 91% / hors 92% · F1 0.905 | voyage 95% / hors 67% · F1 0.828 | voyage 77% / hors 100% · F1 0.850 | voyage 91% / hors 92% · F1 0.905 | voyage 100% / hors 42% · F1 0.726 |
| aveugle_2 · fr | voyage 100% / hors 94% · F1 0.974 | voyage 100% / hors 89% · F1 0.947 | voyage 100% / hors 94% · F1 0.974 | voyage 100% / hors 94% · F1 0.974 | voyage 100% / hors 67% · F1 0.835 |
| aveugle_2 · tn_ar | voyage 76% / hors 50% · F1 0.624 | voyage 76% / hors 44% · F1 0.592 | voyage 71% / hors 61% · F1 0.657 | voyage 76% / hors 50% · F1 0.624 | voyage 94% / hors 11% · F1 0.422 |
| aveugle_2 · tn_lat | voyage 86% / hors 75% · F1 0.806 | voyage 86% / hors 81% · F1 0.835 | voyage 76% / hors 100% · F1 0.865 | voyage 86% / hors 69% · F1 0.776 | voyage 100% / hors 56% · F1 0.789 |