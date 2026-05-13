## TRAQ — Trustworthy Retrieval-Augmented Chatbot

Ce dépôt contient le code et les scripts utilisés pour expérimenter des
méthodes de QA (question-answering) basées sur la récupération d'informations
et la génération (par ex. ChatGPT, Llama-2). Le projet vise à mesurer et
garantir la « couverture » des réponses via des méthodes statistiques (TRAC,
PAC, Bonferroni, etc.).

Organisation principale
- `run/` : implémentations des méthodes (collecte, évaluation, scripts d'expérimentation)
- `data/` : jeux de données bruts (non inclus par défaut)
- `collected_data/` : résultats collectés (prompts, réponses générées, scores)
- `collected_results/` : résultats d'évaluation (TRAC, Bonferroni, PAC, ...)
- `collected_plots/` : graphiques et figures utilisés dans les analyses
- `finetuned_models/` : poids des modèles entraînés (optionnel, volumineux)
- `requirements.txt` : dépendances Python recommandées

Pré-requis
- Python 3.8+ (idéalement dans un environnement virtuel)
- Installer les dépendances :

```bash
python -m venv venv
venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

Remarque : les dossiers `data/` et `collected_data/` contiennent souvent
des fichiers volumineux (FAISS indexes, dumps). Ils ne sont pas inclus dans
le dépôt distant ; récupère-les depuis l'archive de données fournie si
nécessaire. ici : [TRAQ](https://drive.google.com/drive/folders/1irO2-Fu-cpaDhOLEnpc7_-bOgdk0zvu3?usp=drive_link)

Exemples d'utilisation

1) Lancer une collecte / exécution (ChatGPT) :

```bash
cd run
python collect_chatgpt.py --task nq
```

2) Évaluer des méthodes (exemples fournis) :

```bash
# Évaluer avec ChatGPT
./bash/evaluate_chatgpt.bash

# Évaluer avec un modèle open-source (ex: Llama-2)
./bash/evaluate_opensource.bash

# Lancer une évaluation fine via le script principal
python run/traq/traq_chatgpt.py --task nq --alpha 0.1 --seed 42
```

Analyse des résultats

```bash
cd run/traq
python analysis.py --task chatgpt
```

---

Fichier clefs à consulter
- `run/collect/collect_chatgpt.py` : pipeline de collecte et sauvegarde des
	fichiers `.p` utilisés par les scripts d'évaluation.
- `run/traq/traq_chatgpt.py` : script d'évaluation principal (seuils, TRAC,
	PAC, optimisation bayésienne pour les poids).


