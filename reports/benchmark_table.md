| Module | Modèle | Statut | Métrique | Test acc. | Test F1 | Challenge acc. | Challenge F1 | Latence médiane (ms) | Mémoire pic chargement (Mo) | Taille disque (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1. Langue | Char n-grammes + LogReg (type fastText) | exécuté | F1 macro | 0.9739 | 0.9761 | 0.9894 | 0.9892 | 0.71 | 2.1 | 0.34 |
| 1. Langue | Char n-grammes + Naive Bayes | exécuté | F1 macro | 0.9804 | 0.9821 | 1.0 | 1.0 | 0.379 | 1.9 | 0.53 |
| 1. Langue | XLM-RoBERTa fine-tuné | exécuté (script à part) | F1 macro | 0.9608 | 0.9641 | 0.9574 | 0.956 | 25.26 | — | 1081.8 |
| 2. Filtre voyage | Régression logistique (TF-IDF caractères + mots) | exécuté | F1 macro | 0.9935 | 0.9821 | 0.9681 | 0.9642 | 2.32 | 6.9 | 0.41 |
| 2. Filtre voyage | One-Class SVM (TF-IDF → SVD) (comparaison) | exécuté | F1 macro | 0.8235 | 0.7008 | 0.8723 | 0.8634 | 2.206 | 0.4 | 0.26 |
| 2. Filtre voyage | Isolation Forest (XLM-RoBERTa (moyenne des tokens)) (comparaison) | exécuté | F1 macro | 0.6863 | 0.5462 | 0.6277 | 0.6179 | 17.981 | 7.1 | 5.05 |
| 3. Catégorie (10) | MLP from scratch (NumPy) | exécuté | F1 macro | 1.0 | 1.0 | 0.8667 | 0.8529 | 2.516 | 8.7 | 7.1 |
| 3. Sous-catégorie (23) | MLP from scratch (NumPy) | exécuté | F1 macro | 0.9855 | 0.9876 | 0.7333 | 0.6715 | — | — | — |
| 3. Catégorie (10) | Régression logistique hiérarchique | exécuté | F1 macro | 1.0 | 1.0 | 0.8667 | 0.8596 | 2.594 | 2.9 | 1.49 |
| 3. Sous-catégorie (23) | Régression logistique hiérarchique | exécuté | F1 macro | 0.9855 | 0.9876 | 0.7333 | 0.6193 | — | — | — |
| 3. Catégorie (10) | XLM-RoBERTa fine-tuné | exécuté (script à part) | F1 macro | 1.0 | 1.0 | 0.9 | 0.8755 | 9.79 | — | 1081.8 |
| 4. NER (LOC+DATE) | Règles + gazetteer | exécuté | F1 entité (micro) | — | 1.0 | — | 0.9613 | 0.059 | 0.0 | — |
| 4. NER (LOC+DATE) | Classifieur de tokens (LogReg BIO) | exécuté | F1 entité (micro) | — | 1.0 | — | 0.8398 | 0.509 | 1.1 | 0.23 |
| 4. NER (LOC+DATE) | Hybride (règles ∪ modèle) | exécuté | F1 entité (micro) | — | 1.0 | — | 0.9841 | 0.537 | 1.1 | 0.23 |
| 4. NER (LOC+DATE) | spaCy (xx) entraîné | exécuté (script à part) | F1 entité (micro) | — | 0.994 | — | 0.7684 | 1.414 | — | 3.73 |
