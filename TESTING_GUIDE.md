# TESTER LES 3 FONCTIONS PRINCIPALES - GUIDE RAPIDE

## 🎯 LES 3 FONCTIONS

### 1. `coverage(retrieved_true, chatgpt_true, thr_ret, thr_qa)`

**Objectif**: Vérifier si une requête remplit 2 seuils simultanément

**Code minimum**:
```python
import traq_chatgpt as tc
import numpy as np

# Données (3 requêtes)
retrieved_true = [0.95, 0.4, 0.85]      # Score du bon passage
chatgpt_true = [[0.8, 0.9],             # Scores ROUGE des réponses
                [0.6, 0.7],
                [0.75, 0.82]]

# Tester
result = tc.coverage(retrieved_true, chatgpt_true, 0.5, 0.5)
print(result)  # [True, False, True]
print(f"Couverture: {np.mean(result):.0%}")  # 67%
```

**Logique**:
- Query 0: 0.95 ≥ 0.5 ✓ ET max(0.8, 0.9)=0.9 ≥ 0.5 ✓ → **True**
- Query 1: 0.4 < 0.5 ✗ → **False**
- Query 2: 0.85 ≥ 0.5 ✓ ET max(0.75, 0.82)=0.82 ≥ 0.5 ✓ → **True**

**Temps**: ~1 microseconde par requête


### 2. `read_chatgpt_results(task, dir=None)`

**Objectif**: Charger le dataset complet depuis fichiers pickle

**Code minimum**:
```python
import traq_chatgpt as tc
import os

# Spécifier le répertoire
data_dir = os.path.abspath('../../collected_data')

try:
    data = tc.read_chatgpt_results('nq', dir=data_dir)
    print(f"✓ Données chargées: {len(data)} éléments")
    
    # Unpacker
    (retrieved_scores, retrieved_true_scores, queries, answers,
     chatgpt_true_scores, chatgpt_answers, chatgpt_passages,
     chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids,
     chatgpt_probs, ...) = data
     
    print(f"Nombre de requêtes: {len(retrieved_scores)}")
    
except FileNotFoundError as e:
    print(f"✗ Erreur: {e}")
    print(f"  Vérifier que {data_dir} existe")
```

**Tâches disponibles**:
- `'nq'` - Natural Questions
- `'squad1'` - SQuAD 1.1  
- `'trivia'` - TriviaQA
- `'bio'` - BioASQ

**Retourne**: Tuple de 21 éléments (données complètes)

**Temps**: ~10-30 secondes (dépend de la taille)


### 3. `evaluate(..., kernel=1)`

**Objectif**: Évaluation parallélisée complète (complexe!)

**Code minimum** (sur petit sample):
```python
from rouge_score import rouge_scorer
import traq_chatgpt as tc

# Charger (voir fonction 2)
data = tc.read_chatgpt_results('nq', dir='../../collected_data')
(retrieved_scores, retrieved_true_scores, queries, answers,
 chatgpt_true_scores, chatgpt_answers, chatgpt_passages,
 chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids,
 chatgpt_probs, ...) = data

# Limiter à 100 requêtes
n = 100
retrieved_scores = retrieved_scores[:n]
retrieved_true_scores = retrieved_true_scores[:n]
queries = queries[:n]
answers = answers[:n]
chatgpt_true_scores = chatgpt_true_scores[:n]
chatgpt_answers = chatgpt_answers[:n]
chatgpt_semantic_ids = chatgpt_semantic_ids[:n]
chatgpt_probs = chatgpt_probs[:n]

# Initialiser scorer
scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)

# Exécuter (IMPORTANT: kernel=1 au début!)
result = tc.evaluate(
    retrieved_scores,
    queries,
    answers,
    chatgpt_answers,
    chatgpt_semantic_ids,
    chatgpt_probs,
    retrieved_thr=0.5,
    chatgpt_qa_thr=0.3,
    scorer=scorer,
    kernel=1  # ← COMMENCER ICI!
)

coverage, ans_count, semantic_count = result
print(f"Coverage: {coverage:.1%}")
print(f"Semantic count: {semantic_count:.2f}")
```

**Paramètres clés**:
- `retrieved_thr`: Seuil pour la récupération (0.0-1.0)
- `chatgpt_qa_thr`: Seuil pour les réponses (0.0-1.0)
- `kernel`: Nombre de processus (1, 2, 4, 8, ...) - **TOUJOURS START WITH 1!**

**Temps**: 
- 5 secondes (kernel=1, 100 requêtes)
- 30+ minutes (kernel=40, 1M requêtes)


---

## ✅ ORDRE D'EXÉCUTION RECOMMANDÉ

```
1. Tester coverage() → coverage([0.95, 0.4], [[0.8], [0.5]], 0.5, 0.5)
   ✓ Rapide (1µs), pas d'imports externes

2. Si OK → Tester read_chatgpt_results()
   ✓ Vérifie que vos données existent

3. Si OK → Tester evaluate() avec kernel=1 sur petit sample (100 requêtes)
   ✓ Validation complète

4. Si OK → Augmenter progressivement kernel: 2, 4, 8, ...
   ✓ Optimisation
```


---

## 🐛 ERREURS COURANTES

| Erreur | Cause | Solution |
|--------|-------|----------|
| `FileNotFoundError` | `collected_data/` manquant | Vérifier chemin absolu |
| `empty list result` | Seuils trop hauts | Réduire retrieved_thr, qa_thr |
| `Program hanging` | kernel trop élevé | Utiliser kernel=1 |
| `TypeError` | Données mal structurées | Vérifier types et longueurs |


---

## 📊 VARIABLES CLÉS

```python
# Entrées pour coverage()
retrieved_true_scores      [0.95, 0.4, 0.85]         # float
chatgpt_true_scores       [[0.8, 0.9], [0.6], ...]  # list of lists

# Entrées pour evaluate()
retrieved_scores          [[0.95, 0.87], ...]       # list of lists
queries                   ["What is ...", ...]       # list of strings
answers                   [["answer1", ...], ...]    # list of lists
chatgpt_answers          [["ans1", "ans2"], ...]    # list of lists
chatgpt_semantic_ids     [{...}, {...}, ...]        # list of dicts
chatgpt_probs            [{0: 0.8, ...}, ...]       # list of dicts
```


---

## 🔨 EXÉCUTER LE TEST SIMPLE

```bash
# Dans le terminal
cd C:\Users\slakehal\TRAQ
python run/traq/test_simple.py
```

Output:
```
======================================================
TEST 1: coverage() - Simple et rapide
======================================================

Résultat: [True, False, True]
Couverture: 67%

...

✓ Guide terminé - Vous pouvez maintenant tester!
```
