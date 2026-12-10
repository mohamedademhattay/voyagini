# Dataset synthétique — Agent conversationnel pour agence de voyage

- 1 000 requêtes synthétiques : 850 voyage et 150 hors périmètre.
- 5 groupes langue/graphie couvrant les 4 langues/variantes demandées : français (fr), anglais (en), arabe standard (ar), dialecte tunisien en caractères arabes (tn_ar) et dialecte tunisien translittéré en caractères latins (tn_lat).
- 10 catégories de voyage et 20 sous-catégories.
- Colonnes : query_id, query, language, script, is_travel, category, subcategory, intent, locations, dates, source_type, split.
- Découpage train / validation / test stratifié approximativement par langue et statut voyage/hors voyage.

## Limites
Corpus synthétique de démarrage pédagogique. Il ne constitue pas à lui seul un corpus final de qualité : il faut ajouter des formulations naturelles, fautes, variantes dialectales, requêtes complexes et exemples réels anonymisés si autorisés. Faire vérifier un échantillon par deux annotateurs.

Les colonnes locations et dates sont des annotations faibles : contrôler les textes et annoter précisément les offsets des entités avant d'entraîner/évaluer le NER.

## Utilisation
- Langue : classifier query vers language.
- Filtre One-Class SVM : ajuster principalement sur is_travel=1, puis évaluer le rejet de is_travel=0.
- Catégorisation : entraîner sur category et/ou subcategory.
- NER : utiliser locations et dates après vérification et annotation des offsets.
- Modèle from scratch : comparer MLP/CNN/LSTM texte avec XLM-RoBERTa fine-tuné sur une tâche définie.
- Ne jamais fusionner train/validation/test avant l'évaluation.

Données entièrement fictives, sans données personnelles réelles.
