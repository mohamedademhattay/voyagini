Voyages acceptés / hors voyage rejetés (et F1 macro quand les deux classes sont présentes).

| Jeu | filtre actuel (binaire + intentions + règle) | binaire OU Isolation Forest | fusion binaire + Isolation Forest | filtre actuel OU Isolation Forest |
|---|---|---|---|---|
| validation | voyage 100% / hors 95% · F1 0.981 | voyage 99% / hors 97% · F1 0.966 | voyage 100% / hors 94% · F1 0.978 | voyage 99% / hors 97% · F1 0.966 |
| test | voyage 97% / hors 88% · F1 0.792 | voyage 89% / hors 93% · F1 0.637 | voyage 97% / hors 82% · F1 0.777 | voyage 89% / hors 93% · F1 0.637 |
| test_hardneg | voyage — / hors 85% | voyage — / hors 90% | voyage — / hors 73% | voyage — / hors 93% |
| challenge | voyage 96% / hors 92% · F1 0.933 | voyage 86% / hors 97% · F1 0.848 | voyage 97% / hors 89% · F1 0.932 | voyage 86% / hors 97% · F1 0.848 |
| controles | voyage 94% / hors — | voyage 69% / hors — | voyage 94% / hors — | voyage 69% / hors — |
| aveugle_1 | voyage 59% / hors 78% · F1 0.643 | voyage 42% / hors 88% · F1 0.569 | voyage 67% / hors 74% · F1 0.675 | voyage 41% / hors 88% · F1 0.558 |