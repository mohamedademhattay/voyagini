| Module | Modèle | Val F1 | Test acc. | Test F1 | Challenge acc. | Challenge F1 | Latence (ms) | Taille (Mo) |
|---|---|---|---|---|---|---|---|---|
| Langue | Char n-grammes + Naive Bayes | 0.8916 | 0.9473 | 0.9471 | 0.9727 | 0.9697 | 1.19 | 3.88 |
| Intention | MLP NumPy from scratch — TF-IDF car.+mots | 0.7351 | 0.6094 | 0.6232 | 0.8 | 0.7738 | 1.59 | 47.79 |
| Intention | k-NN cosinus (k=20) — multilingual-e5-small (gelé) | 0.3812 | 0.4526 | 0.4551 | 0.6278 | 0.6162 | 0.46 | 17.19 |
| Intention | k-NN cosinus (k=20) — paraphrase-multilingual-MiniLM-L12-v2 (gelé) | 0.5332 | 0.4551 | 0.4526 | 0.5611 | 0.5224 | 0.53 | 17.19 |
| Intention | MLP NumPy from scratch — multilingual-e5-small (gelé) | 0.7098 | 0.6177 | 0.6247 | 0.7167 | 0.6869 | 0.37 | 0.45 |
| Intention | MLP NumPy from scratch — paraphrase-multilingual-MiniLM-L12-v2 (gelé) | 0.7532 | 0.5786 | 0.589 | 0.7222 | 0.6798 | 0.04 | 0.45 |
| Intention | multilingual-e5-small fine-tuné **(retenu)** | 0.8272 | 0.7058 | 0.71 | 0.8444 | 0.8346 | 60.91 | 492.85 |
| Entités | Règles + gazetteer (v2) | 0.7025 | — | 0.651 | — | 0.9075 | 0.12 | — |
| Entités | multilingual-e5-small fine-tuné (tokens BIO) | 0.8617 | — | 0.7767 | — | 0.8541 | 9.11 | — |
| Entités | Hybride (règles prioritaires + modèle) — règles pour BUDGET **(retenu)** | 0.8638 | — | 0.781 | — | 0.8618 | 11.13 | — |
