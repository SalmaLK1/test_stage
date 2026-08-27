# Conformal Prediction (CP) for RAG Systems

Ensemble complet de fonctions pour appliquer la **Conformal Prediction** sur n'importe quel RAG simple.

## 📦 Contenu

### Module Principal: `misc/conformal_prediction_utils.py`

**8 catégories de fonctions:**

#### 1. **Scoring Functions** - Calculer les scores
```python
compute_retrieval_scores(query, passages, embed_model)
  → Scores de similarité cosinus (query vs passages)

compute_qa_score(pred_answer, gold_answers, metric="rouge1")
  → Score ROUGE (réponse prédite vs références)

compute_semantic_similarity_qa(pred_answer, gold_answers, embed_model)
  → Alternative: similarité embedding (plus flexible)
```

#### 2. **Threshold Calibration** - Estimer les seuils
```python
compute_threshold_quantile(scores_per_example, alpha)
  → Seuil = quantile (1-alpha) des scores max

calibrate_thresholds(cal_retrieved_scores, cal_qa_scores, alpha_retrieve, alpha_qa)
  → Retourne (retrieval_thr, qa_thr) calibrés
```

#### 3. **Conformal Prediction Rule** - Appliquer la règle
```python
apply_cp_rule(retrieval_score, qa_score, retrieved_thr, qa_thr)
  → Retourne {"retrieved_ok": bool, "qa_ok": bool, "covered": bool}

check_coverage_batch(retrieved_scores_list, qa_scores_list, thr1, thr2)
  → Couvertage sur un batch entier
```

#### 4. **Data Collection** - Collecter les scores de votre RAG
```python
collect_rag_scores(queries, passages_by_query, generated_answers, 
                   gold_answers_by_query, embed_model)
  → (retrieval_scores, qa_scores)
```

#### 5. **Data Split** - Diviser les données
```python
train_cal_test_split(data_size, train_frac=0.3, cal_frac=0.3)
  → (train_idx, cal_idx, test_idx)
```

#### 6. **Evaluation Metrics** - Mesurer la couvertage
```python
compute_coverage_metrics(coverages, retrieved_oks, qa_oks)
  → {"coverage": float, "retrieval_coverage": float, "qa_coverage": float}
```

#### 7. **Serialization** - Sauvegarder/charger
```python
save_scores(scores, filepath)
load_scores(filepath)
```

#### 8. **Complete Pipeline** - Workflow end-to-end
```python
run_cp_pipeline(queries, passages_by_query, generated_answers, 
                gold_answers_by_query, alpha_retrieve=0.1, alpha_qa=0.1)
  → Results dict avec thresholds et coverage
```

## 🚀 Utilisation Rapide

### Option 1: Pipeline complet (3 lignes)
```python
from misc.conformal_prediction_utils import run_cp_pipeline

results = run_cp_pipeline(
    queries=your_queries,
    passages_by_query=your_passages,
    generated_answers=your_answers,
    gold_answers_by_query=your_gold_answers
)
print(f"Coverage: {results['test_coverage']:.4f}")
```

### Option 2: Étapes individuelles (plus flexible)
```python
from misc.conformal_prediction_utils import *

# 1. Charger le modèle
embed_model = get_embedding_model()

# 2. Collecter les scores
ret_scores, qa_scores = collect_rag_scores(
    queries, passages, gen_answers, gold_answers, embed_model
)

# 3. Calibrer
retrieved_thr, qa_thr = calibrate_thresholds(
    cal_ret_scores, [[s] for s in cal_qa_scores],
    alpha_retrieve=0.1, alpha_qa=0.1
)

# 4. Évaluer
coverages, coverage_rate = check_coverage_batch(
    test_ret_scores, test_qa_scores, retrieved_thr, qa_thr
)
```

### Option 3: Cas par cas (personnalisé)
```python
from misc.conformal_prediction_utils import *

embed_model = get_embedding_model()

for query, passages, gen_answer, gold_answers in data:
    # Scores
    ret_scores = compute_retrieval_scores(query, passages, embed_model)
    qa_score = compute_qa_score(gen_answer, gold_answers)
    
    # Rule
    result = apply_cp_rule(max(ret_scores), qa_score, thr1, thr2)
    print(f"Covered: {result['covered']}")
```

## 📊 Entrées/Sorties attendues

### Format d'entrée
```python
queries: List[str]
  = ["What is...?", "How many...?"]

passages_by_query: List[List[str]]
  = [["Passage 1a", "Passage 1b"], ["Passage 2a"]]

generated_answers: List[str]
  = ["Answer 1", "Answer 2"]

gold_answers_by_query: List[List[str]]
  = [["Ref 1a", "Ref 1b"], ["Ref 2"]]
```

### Format de sortie
```python
results = {
    "retrieval_threshold": 0.42,
    "qa_threshold": 0.35,
    "test_coverage": 0.92,
    "test_metrics": {
        "coverage": 0.92,
        "retrieval_coverage": 0.95,
        "qa_coverage": 0.96
    },
    "target_alpha_retrieve": 0.1,
    "target_alpha_qa": 0.1
}
```

## 🔧 Paramètres clés

### `alpha_retrieve` et `alpha_qa`
- **Définition**: Taux d'erreur toléré
- **Plage**: 0 à 1
- **Exemples**:
  - `alpha=0.1` → 90% de couvertage cible
  - `alpha=0.05` → 95% de couvertage cible
  - `alpha=0.2` → 80% de couvertage cible

### `qa_metric`
- `"rouge1"` (défaut): ROUGE-1 F1 score
- `"rouge2"`: ROUGE-2 F1 score
- `"rougeL"`: ROUGE-L F1 score
- Custom: remplacer `compute_qa_score()` par votre métrique

### `model_name`
- `"all-MiniLM-L6-v2"` (défaut, fast)
- `"all-mpnet-base-v2"` (meilleure qualité)
- Tout modèle compatible `SentenceTransformers`

## 📋 Exemples Complets

Voir `examples_cp_usage.py` pour:
1. **Example 1**: Simple RAG avec données fictives
2. **Example 2**: Étapes détaillées (step-by-step)
3. **Example 3**: Minimal (juste l'essentiel)

**Exécuter:**
```bash
cd c:\Users\slakehal\TRAQ
python examples_cp_usage.py
```

## 📝 Adapter à votre RAG

### Étape 1: Remplacer les données
```python
# Dans examples_cp_usage.py, modifier load_your_rag_data():
queries = load_queries_from_your_dataset()
passages_by_query = retrieve_from_your_database()
generated_answers = llm.generate(queries)
gold_answers_by_query = load_ground_truth()
```

### Étape 2: Choisir la métrique QA
- ROUGE: stricte, rapide ✓ défaut
- Semantic (embedding): flexible, plus lent
- Custom: implémenter `compute_qa_score()`

### Étape 3: Ajuster alpha
- Plus de couvertage? → diminuer `alpha` (0.05, 0.01)
- Plus strict? → augmenter `alpha` (0.2, 0.3)

## 🎯 Cas d'usage typiques

### Use Case 1: Évaluer la fiabilité de votre RAG
```python
results = run_cp_pipeline(your_data, alpha_retrieve=0.1, alpha_qa=0.1)
print(f"Only {results['test_coverage']*100:.1f}% of outputs are reliable")
```

### Use Case 2: Rejeter les sorties non fiables
```python
retrieved_thr, qa_thr = calibrate_thresholds(cal_data, alpha=0.1)

# En production:
ret_score = compute_retrieval_scores(query, passages)
qa_score = compute_qa_score(answer, refs)
if max(ret_score) >= retrieved_thr and qa_score >= qa_thr:
    use_answer()
else:
    fallback_to_human_review()
```

### Use Case 3: Analyzer par composant
```python
metrics = compute_coverage_metrics(coverages, retrieved_oks, qa_oks)
print(f"Retrieval: {metrics['retrieval_coverage']:.2%}")
print(f"QA: {metrics['qa_coverage']:.2%}")
# Identifier quel composant est le goulot
```

## 📚 Dépendances

```
rouge-score
sentence-transformers
numpy
scikit-learn
```

Installé via:
```bash
pip install rouge-score sentence-transformers scikit-learn
```

## 💡 Tips & Tricks

1. **Score vide?** Vérifier que `gold_answers` n'est pas vide
2. **Threshold trop bas?** Augmenter `alpha` (être moins strict)
3. **Pas assez de couvertage?** Vérifier que le RAG récupère les bons passages
4. **Comparaison multi-projets?** Utiliser les mêmes `alpha` et modèles

## 📞 Questions fréquentes

**Q: Comment gérer les cas où il n'y a pas de gold answers?**
R: Utiliser `compute_semantic_similarity_qa()` ou implémenter un vérificateur.

**Q: Peut-on utiliser un modèle DPR existant pour les scores?**
R: Oui, remplacer `compute_retrieval_scores()` par votre scorer custom.

**Q: Calibrer sur quel % des données?**
R: 30% pour calibration est typique. Ajuster si dataset petit.

**Q: Comment exporter les seuils pour production?**
R: `save_scores({"ret_thr": 0.42, "qa_thr": 0.35}, "thresholds.pkl")`
puis `thresholds = load_scores("thresholds.pkl")` en prod.

---

✅ **Module prêt à l'emploi** - Copier-coller dans votre projet RAG!
