### A. Données (modèle binaire seul)

| Variante | pièges rejetés | test : voyages acceptés | test : hors voyage rejetés | challenge : exactitude | contrôles acceptés | aveugle : voyages acceptés | aveugle : hors voyage rejetés |
|---|---|---|---|---|---|---|---|
| v1 (+ pièges) | 74% | 95% | 88% | 92% | 62% | 68% | 55% |
| v2 (+ voyages contrastés) | 73% | 94% | 82% | 94% | 75% | 65% | 76% |
| v3 (+ messages courts, arabizi incohérent) | 69% | 95% | 85% | 96% | 94% | 64% | 74% |
| v4 (en service) | 72% | 97% | 82% | 96% | 94% | 70% | 74% |

### B. Décision (modèle v4)

| Variante | pièges rejetés | test : voyages acceptés | test : hors voyage rejetés | challenge : exactitude | contrôles acceptés | aveugle : voyages acceptés | aveugle : hors voyage rejetés |
|---|---|---|---|---|---|---|---|
| intentions seules (argmax) | 81% | 96% | 82% | 96% | 81% | 57% | 76% |
| binaire seul | 72% | 97% | 82% | 96% | 94% | 70% | 74% |
| fusion 50/50 | 82% | 97% | 88% | 96% | 94% | 60% | 78% |
| fusion 50/50 + règle derja (en service) | 85% | 97% | 88% | 96% | 94% | 56% | 78% |
