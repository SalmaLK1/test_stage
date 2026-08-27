"""
Conformal Prediction (CP) utilities for RAG systems.
Simple and reusable functions for applying CP to any RAG-based project.
"""

import numpy as np
import pickle
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer
from collections import Counter


# ============================================================================
# 1. SCORING FUNCTIONS - Calculate retrieval and QA scores
# ============================================================================

def get_embedding_model(model_name="all-MiniLM-L6-v2"):
    """Load a pre-trained sentence embedding model."""
    return SentenceTransformer(model_name)


def compute_retrieval_scores(query: str, passages: List[str], 
                             embed_model: SentenceTransformer) -> np.ndarray:
    """
    Compute cosine similarity scores between a query and passages.
    
    Args:
        query: Input question/query
        passages: List of candidate passages
        embed_model: Sentence embedding model
    
    Returns:
        Array of similarity scores (one per passage)
    """
    if not passages:
        return np.array([0.0])
    
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    p_emb = embed_model.encode(passages, convert_to_numpy=True)
    scores = cosine_similarity(q_emb, p_emb)[0]
    return scores


def compute_qa_score(pred_answer: str, gold_answers: List[str], 
                    metric: str = "rouge1") -> float:
    """
    Compute QA score: max similarity between predicted answer and any gold answer.
    
    Args:
        pred_answer: Predicted answer from LLM
        gold_answers: List of reference/gold answers
        metric: Metric to use ("rouge1", "rouge2", "rougeL")
    
    Returns:
        Best F1 score across all gold answers
    """
    if not gold_answers:
        return 0.0
    
    scorer = rouge_scorer.RougeScorer([metric], use_stemmer=True)
    best_score = 0.0
    
    for gold in gold_answers:
        score = scorer.score(gold, pred_answer)
        f1 = score[metric][2]  # F1 score
        best_score = max(best_score, f1)
    
    return best_score


def compute_semantic_similarity_qa(pred_answer: str, gold_answers: List[str], 
                                   embed_model: SentenceTransformer) -> float:
    """
    Alternative QA score using semantic embeddings (cosine similarity).
    Useful when ROUGE is too strict.
    
    Args:
        pred_answer: Predicted answer
        gold_answers: List of reference answers
        embed_model: Embedding model
    
    Returns:
        Max cosine similarity score
    """
    if not gold_answers:
        return 0.0
    
    pred_emb = embed_model.encode([pred_answer], convert_to_numpy=True)
    gold_embs = embed_model.encode(gold_answers, convert_to_numpy=True)
    sims = cosine_similarity(pred_emb, gold_embs)[0]
    return float(np.max(sims))


# ============================================================================
# 2. THRESHOLD CALIBRATION - Estimate thresholds from calibration data
# ============================================================================

def compute_threshold_quantile(scores_per_example: List[List[float]], 
                               alpha: float) -> float:
    """
    Compute threshold as (1-alpha) quantile of max scores per example.
    
    Args:
        scores_per_example: List of score lists (one list per example)
        alpha: Target error rate (e.g., 0.1 for 90% coverage)
    
    Returns:
        Threshold value
    """
    max_scores = []
    for scores in scores_per_example:
        if len(scores) > 0:
            max_scores.append(max(scores))
        else:
            max_scores.append(0.0)
    
    if not max_scores:
        return 0.5
    
    threshold = float(np.quantile(max_scores, 1.0 - alpha))
    return threshold


def calibrate_thresholds(
    cal_retrieved_scores: List[List[float]],
    cal_qa_scores: List[float],
    alpha_retrieve: float = 0.05,
    alpha_qa: float = 0.05
) -> Tuple[float, float]:
    """
    Calibrate retrieval and QA thresholds on a calibration set.
    
    Args:
        cal_retrieved_scores: Calibration retrieval scores (list per example)
        cal_qa_scores: Calibration QA scores (one per example)
        alpha_retrieve: Target error rate for retrieval
        alpha_qa: Target error rate for QA
    
    Returns:
        (retrieved_threshold, qa_threshold)
    """
    retrieved_thr = compute_threshold_quantile(cal_retrieved_scores, alpha_retrieve)
    qa_scores_scalar = []
    for scores in cal_qa_scores:
        if isinstance(scores, (list, np.ndarray)) and len(scores) > 0:
            qa_scores_scalar.append([max(scores)])
        else:
            qa_scores_scalar.append([scores])
    
    qa_thr = compute_threshold_quantile(qa_scores_scalar, alpha_qa)
    
    return retrieved_thr, qa_thr


# ============================================================================
# 3. CONFORMAL PREDICTION RULE - Check if example is covered
# ============================================================================

def apply_cp_rule(
    retrieval_score: float,
    qa_score: float,
    retrieved_thr: float,
    qa_thr: float
) -> Dict[str, bool]:
    """
    Apply conformal prediction rule: both conditions must hold.
    
    Args:
        retrieval_score: Retrieval similarity score
        qa_score: QA correctness score
        retrieved_thr: Retrieval threshold
        qa_thr: QA threshold
    
    Returns:
        Dict with boolean flags:
            - "retrieved_ok": retrieval_score >= retrieved_thr
            - "qa_ok": qa_score >= qa_thr
            - "covered": both conditions satisfied
    """
    return {
        "retrieved_ok": retrieval_score >= retrieved_thr,
        "qa_ok": qa_score >= qa_thr,
        "covered": (retrieval_score >= retrieved_thr) and (qa_score >= qa_thr)
    }


def check_coverage_batch(
    retrieved_scores_list: List[List[float]],
    qa_scores_list: List[float],
    retrieved_thr: float,
    qa_thr: float
) -> Tuple[List[bool], float]:
    """
    Check coverage on a batch of examples.
    
    Args:
        retrieved_scores_list: List of retrieval score lists
        qa_scores_list: List of QA scores
        retrieved_thr: Retrieval threshold
        qa_thr: QA threshold
    
    Returns:
        (list of booleans indicating coverage, coverage rate)
    """
    coverages = []
    for ret_scores, qa_score in zip(retrieved_scores_list, qa_scores_list):
        best_ret = max(ret_scores) if ret_scores else 0.0
        result = apply_cp_rule(best_ret, qa_score, retrieved_thr, qa_thr)
        coverages.append(result["covered"])
    
    coverage_rate = float(np.mean(coverages)) if coverages else 0.0
    return coverages, coverage_rate


# ============================================================================
# 4. DATA COLLECTION - Collect scores from your RAG
# ============================================================================

def collect_rag_scores(
    queries: List[str],
    passages_by_query: List[List[str]],
    generated_answers: List[str],
    gold_answers_by_query: List[List[str]],
    embed_model: SentenceTransformer,
    qa_metric: str = "rouge1"
) -> Tuple[List[List[float]], List[float]]:
    """
    Collect retrieval and QA scores from your RAG outputs.
    
    Args:
        queries: List of input queries
        passages_by_query: List of passage lists (one per query)
        generated_answers: List of answers generated by your LLM
        gold_answers_by_query: List of reference answer lists
        embed_model: Embedding model for scoring
        qa_metric: Metric for QA evaluation
    
    Returns:
        (retrieval_scores, qa_scores)
    """
    retrieval_scores = []
    qa_scores = []
    
    for query, passages, gen_ans, gold_ans in zip(
        queries, passages_by_query, generated_answers, gold_answers_by_query
    ):
        # Compute retrieval scores
        ret_scores = compute_retrieval_scores(query, passages, embed_model)
        retrieval_scores.append(ret_scores.tolist())
        
        # Compute QA score
        qa_score = compute_qa_score(gen_ans, gold_ans, metric=qa_metric)
        qa_scores.append(qa_score)
    
    return retrieval_scores, qa_scores


# ============================================================================
# 5. DATA SPLIT - Split data into calibration and test sets
# ============================================================================

def split_data(data: List, indices: List[int]) -> List:
    """
    Split data by indices.
    
    Args:
        data: Full data list
        indices: Indices to select
    
    Returns:
        Subset of data
    """
    return [data[i] for i in indices if i < len(data)]


def train_cal_test_split(
    data_size: int,
    train_frac: float = 0.3,
    cal_frac: float = 0.3,
    seed: int = 42
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split indices into train, calibration, and test sets.
    
    Args:
        data_size: Total number of examples
        train_frac: Fraction for training (unused in CP, but kept for compatibility)
        cal_frac: Fraction for calibration
        seed: Random seed
    
    Returns:
        (train_indices, cal_indices, test_indices)
    """
    np.random.seed(seed)
    indices = np.arange(data_size)
    np.random.shuffle(indices)
    
    n_train = int(data_size * train_frac)
    n_cal = int(data_size * cal_frac)
    
    train_idx = indices[:n_train]
    cal_idx = indices[n_train:n_train + n_cal]
    test_idx = indices[n_train + n_cal:]
    
    return list(train_idx), list(cal_idx), list(test_idx)


# ============================================================================
# 6. EVALUATION METRICS - Measure coverage and other metrics
# ============================================================================

def compute_coverage_metrics(
    coverages: List[bool],
    retrieved_oks: List[bool] = None,
    qa_oks: List[bool] = None
) -> Dict[str, float]:
    """
    Compute coverage metrics.
    
    Args:
        coverages: List of boolean coverage flags
        retrieved_oks: (Optional) Boolean flags for retrieval threshold
        qa_oks: (Optional) Boolean flags for QA threshold
    
    Returns:
        Dict with metrics:
            - "coverage": overall coverage rate
            - "retrieval_coverage": if provided
            - "qa_coverage": if provided
    """
    metrics = {}
    
    if coverages:
        metrics["coverage"] = float(np.mean(coverages))
    
    if retrieved_oks:
        metrics["retrieval_coverage"] = float(np.mean(retrieved_oks))
    
    if qa_oks:
        metrics["qa_coverage"] = float(np.mean(qa_oks))
    
    return metrics


# ============================================================================
# 7. SERIALIZATION - Save and load scores
# ============================================================================

def save_scores(scores: any, filepath: str) -> None:
    """Save scores to pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(scores, f)
    print(f"Saved to {filepath}")


def load_scores(filepath: str) -> any:
    """Load scores from pickle file."""
    with open(filepath, 'rb') as f:
        scores = pickle.load(f)
    return scores


# ============================================================================
# 8. COMPLETE PIPELINE - End-to-end CP evaluation
# ============================================================================

def run_cp_pipeline(
    queries: List[str],
    passages_by_query: List[List[str]],
    generated_answers: List[str],
    gold_answers_by_query: List[List[str]],
    model_name: str = "all-MiniLM-L6-v2",
    alpha_retrieve: float = 0.1,
    alpha_qa: float = 0.1,
    seed: int = 42,
    qa_metric: str = "rouge1"
) -> Dict:
    """
    Complete CP pipeline: collect scores, calibrate, evaluate.
    
    Args:
        queries: List of queries
        passages_by_query: Retrieved passages for each query
        generated_answers: LLM-generated answers
        gold_answers_by_query: Reference answers
        model_name: Embedding model
        alpha_retrieve: Target retrieval error rate
        alpha_qa: Target QA error rate
        seed: Random seed
        qa_metric: QA evaluation metric
    
    Returns:
        Dict with results:
            - "retrieval_threshold": calibrated threshold
            - "qa_threshold": calibrated threshold
            - "test_coverage": coverage on test set
            - "test_metrics": detailed metrics
    """
    print("Loading embedding model...")
    embed_model = get_embedding_model(model_name)
    
    print("Collecting scores...")
    retrieval_scores, qa_scores = collect_rag_scores(
        queries, passages_by_query, generated_answers, 
        gold_answers_by_query, embed_model, qa_metric=qa_metric
    )
    
    print("Splitting data...")
    _, cal_idx, test_idx = train_cal_test_split(
        len(queries), train_frac=0.3, cal_frac=0.3, seed=seed
    )
    
    cal_ret_scores = split_data(retrieval_scores, cal_idx)
    cal_qa_scores = split_data(qa_scores, cal_idx)
    test_ret_scores = split_data(retrieval_scores, test_idx)
    test_qa_scores = split_data(qa_scores, test_idx)
    
    print("Calibrating thresholds...")
    retrieved_thr, qa_thr = calibrate_thresholds(
        cal_ret_scores, [[s] for s in cal_qa_scores],
        alpha_retrieve=alpha_retrieve,
        alpha_qa=alpha_qa
    )
    
    print("Evaluating on test set...")
    coverages, coverage_rate = check_coverage_batch(
        test_ret_scores, test_qa_scores, retrieved_thr, qa_thr
    )
    
    # Detailed metrics
    test_ret_oks = [max(s) >= retrieved_thr for s in test_ret_scores]
    test_qa_oks = [s >= qa_thr for s in test_qa_scores]
    metrics = compute_coverage_metrics(coverages, test_ret_oks, test_qa_oks)
    
    results = {
        "retrieval_threshold": retrieved_thr,
        "qa_threshold": qa_thr,
        "test_coverage": coverage_rate,
        "test_metrics": metrics,
        "target_alpha_retrieve": alpha_retrieve,
        "target_alpha_qa": alpha_qa,
    }
    
    return results


# ============================================================================
# EXAMPLE USAGE
# ============================================================================
if __name__ == "__main__":
    # Example: minimal test
    print("CP Utilities loaded successfully.")
    print("Use: from misc.conformal_prediction_utils import *")
