# Aide à la Décision d'Investissement (Investment Decision Aid)

> **Projet de Génie Logiciel et Données (L2 Informatique)**  
> Application web interactive d'aide à la décision d'investissement basée sur l'apprentissage automatique (Random Forest) et développée avec **Streamlit**.

---

## 📌 Présentation du Projet

Cette application pédagogique permet à un utilisateur de saisir un budget d'investissement en dollars américains (USD) et de sélectionner une catégorie d'actifs financiers (**Actions** ou **Cryptomonnaies**). L'outil :

1. **Valide le budget saisi** (minimum 10 USD), calcule les frais d'opération et le budget net, et évalue le niveau de risque associé aux frais (**EF3**, **EF4**, **RG1–RG3**).
2. **Analyse 10 actifs liquides** de la catégorie choisie grâce à un modèle d'apprentissage supervisé `RandomForestClassifier` prédisant la tendance à horizon 5 jours ouvrés (**EF5**, **EF6**, **EF8**, **RG6–RG9**).
3. **Persiste les modèles entraînés** sur disque dans le dossier `models/` avec leurs métadonnées JSON, réutilisables pendant 7 jours pour optimiser le temps de calcul (**EF15–EF17**, **RG10–RG12**, **ENF2**).
4. **Recommande la meilleure opportunité haussière** et calcule la quantité exacte de parts achetables (parts entières pour les actions, fractions décimales pour les cryptomonnaies) (**EF9**, **EF10**, **RG4**, **RG5**, **RG8**).
5. **Affiche le classement complet** des 10 actifs analysés avec leur probabilité de hausse, la fiabilité du modèle par rapport à la baseline, la date et le statut d'entraînement (**EF11**, **EF18**).
6. **Propose un graphique interactif** du cours de clôture récent et des moyennes mobiles (SMA 10 et SMA 50) pour l'actif sélectionné (**EF14**).
7. **Permet de forcer le réentraînement** des modèles via un bouton dédié (**EF19**).

> ⚠️ **Avertissement :** Cette application est un outil pédagogique et de démonstration technique. Elle ne constitue en aucun cas un conseil financier ou en investissement.

---

## 🏗️ Architecture et Modularité (ENF3)

Le projet respecte rigoureusement le principe de séparation des responsabilités. Chaque module possède un rôle précis :

```
invest-advisor/
├── app.py                  # Interface utilisateur Streamlit (zéro logique métier)
├── src/
│   ├── validator.py        # Validation budget, calcul frais, parts achetables (fonctions pures)
│   ├── finder.py           # Définition des listes d'actifs (10 Actions, 10 Cryptos)
│   ├── pipeline.py         # Récupération yfinance, features, entraînement, prédiction, ranking
│   └── model_store.py      # Persistance atomique et validation des modèles dans models/
├── tests/
│   ├── test_validator.py   # Tests unitaires de validation et dimensionnement
│   ├── test_model_store.py # Tests unitaires de persistance, atomicité et sécurité
│   ├── test_finder.py      # Tests unitaires de la liste d'actifs
│   ├── test_pipeline.py    # Tests unitaires et d'intégration du cycle de vie ML
│   └── test_app.py         # Tests d'interface utilisateur Streamlit AppTest
├── models/                 # Modèles entraînés (.joblib) et métadonnées (.json) (ignoré par Git)
├── docs/
│   ├── SPEC.md             # Spécification détaillée des exigences (EF/ENF/RG)
│   ├── BUILD_PLAN.md       # Plan de développement par phases
│   ├── TEST_REPORT.md      # Rapport complet des tests et benchmarks de performance
│   └── cahier_des_charges.pdf # Document source du projet
├── requirements.txt        # Dépendances Python épinglées (scikit-learn==1.5.2)
└── README.md
```

### Règles d'isolation strictes
- **`app.py`** : Ne contient aucune logique de calcul ou de Machine Learning ; il orchestre l'interface utilisateur Streamlit.
- **`src/pipeline.py`** : Est le **seul** module qui interroge l'API `yfinance` et qui dialogue avec `src/model_store.py`.
- **`src/model_store.py`** : Est le **seul** module habilité à lire et écrire dans le dossier `models/`.
- **Aucune base de données** : Le budget, les choix et les prédictions résident exclusivement en mémoire vive (`st.session_state`), tandis que les historiques de prix sont mis en cache via `@st.cache_data`.

---

## ⚡ Cycle de Vie et Performance des Modèles (ENF2, RG10–RG15)

Pour chaque actif analysé :
1. **Contrôle de validité :** Le module `model_store` vérifie si un modèle sauvegardé existe et est valide :
   - Fichier non corrompu et lisible.
   - Âge du modèle `< 7 jours` (**RG10**).
   - Version de `scikit-learn` identique à la version actuelle (`1.5.2`) (**RG11**).
   - Liste et ordre des features strictement identiques (**RG11**).
2. **Réutilisation vs Entraînement :**
   - **Si valide :** Le modèle est rechargé instantanément depuis le disque (`from_cache=True`).
   - **Si absent ou expiré :** Téléchargement de 2 ans d'historique, calcul des indicateurs techniques, entraînement du modèle Random Forest, et sauvegarde atomique (**ENF8**).
3. **Prédiction toujours actualisée (RG12) :** Même lorsqu'un modèle est réutilisé, les cours récents sont systématiquement consultés pour prédire sur la dernière ligne de cotation disponible.

### Résultat du Benchmark de Performance
Mesuré sur l'analyse complète de 10 actifs avec `yfinance` :
- **Actions :** **5.01 s** (1er run, entraînement) ➔ **0.36 s** (2e run, réutilisation) — **13.9x plus rapide**
- **Cryptomonnaies :** **4.71 s** (1er run, entraînement) ➔ **0.42 s** (2e run, réutilisation) — **11.3x plus rapide**

Consultez [`docs/TEST_REPORT.md`](file:///c:/Users/mhamd/Downloads/invest-advisor/docs/TEST_REPORT.md) pour le rapport de test complet et détaillé.

---

## 🚀 Démarrage Rapide

### Prérequis
- Python ≥ 3.10 (testé sous Python 3.12)
- Accès à Internet pour le téléchargement des cotations Yahoo Finance

### Installation
```bash
# 1. Cloner le dépôt et se placer à la racine
cd invest-advisor

# 2. Créer et activer un environnement virtuel
python -m venv .venv
# Sur Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Sur Linux / macOS :
source .venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

### Lancement de la Suite de Tests
Tous les tests s'exécutent **100 % hors-ligne** sans aucun appel réseau externe :
```bash
pytest -v
```
*Résultat attendu : 81 tests passés avec succès.*

### Lancement de l'Application Web
```bash
streamlit run app.py
```
L'application s'ouvre automatiquement dans votre navigateur par défaut à l'adresse `http://localhost:8501`.

---

## 🔒 Sécurité et Robustesse (ENF8, ENF9, RG15)

- **Écritures atomiques (ENF8) :** Les fichiers de modèles (`.joblib`) et de métadonnées (`.json`) sont écrits dans des fichiers temporaires uniques avant d'être renommés via `os.replace`. Aucune interruption de processus ne peut laisser un fichier corrompu.
- **Sécurité anti-traversée de chemin (ENF9) :** Les symboles d'actifs sont validés par expression régulière (`^[A-Za-z0-9._-]{1,20}$`). Aucun chemin malveillant (`../`) n'est accepté et aucun upload de fichier n'est autorisé.
- **Tolérance aux pannes (RG15) :** Si le dossier `models/` est en lecture seule ou inaccessible en écriture, l'application continue son analyse avec les modèles en mémoire et avertit discrètement l'utilisateur sans planter.

---

## 📄 Documentation de Référence

- [`docs/SPEC.md`](file:///c:/Users/mhamd/Downloads/invest-advisor/docs/SPEC.md) : Cahier des charges exhaustif avec matrice de traçabilité EF/ENF/RG.
- [`docs/BUILD_PLAN.md`](file:///c:/Users/mhamd/Downloads/invest-advisor/docs/BUILD_PLAN.md) : Plan de construction par phases.
- [`docs/TEST_REPORT.md`](file:///c:/Users/mhamd/Downloads/invest-advisor/docs/TEST_REPORT.md) : Rapport d'exécution des tests pytest et mesures de performance.
- [`AGENTS.md`](file:///c:/Users/mhamd/Downloads/invest-advisor/AGENTS.md) : Règles d'ingénierie logicielle et contraintes d'architecture.
