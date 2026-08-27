"""
Example: How to use CP utilities on a simple RAG project.
This script shows a complete workflow from raw RAG outputs to CP evaluation.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from misc.conformal_prediction_utils import (
    run_cp_pipeline,
    compute_retrieval_scores,
    compute_qa_score,
    calibrate_thresholds,
    check_coverage_batch,
    get_embedding_model,
    save_scores,
    load_scores
)


# ============================================================================
# STEP 1: Mock your RAG data (replace with your actual data)
# ============================================================================

def load_your_rag_data():
    """
    Replace this with code to load your actual RAG outputs.
    Expected format:
    - queries: list of strings
    - passages_by_query: list of list of strings
    - generated_answers: list of strings
    - gold_answers_by_query: list of list of strings
    """
    
    # EXAMPLE DATA (replace with your real data)
    queries = [
        "What is the capital of France?",
        "Who wrote Romeo and Juliet?",
        "What is the chemical formula of water?",
        "How many planets are in our solar system?",
        "What is the largest ocean on Earth?",
    ]
    
    passages_by_query = [
        ["Paris is the capital of France.", "France is located in Europe."],
        ["William Shakespeare wrote Romeo and Juliet.", "It was published in 1597."],
        ["Water has the chemical formula H2O.", "Water is essential for life."],
        ["There are 8 planets in our solar system.", "Mercury, Venus, Earth, Mars..."],
        ["The Pacific Ocean is the largest ocean.", "It covers about 165 million km2."],
    ]
    
    generated_answers = [
        "The capital of France is Paris.",
        "William Shakespeare wrote Romeo and Juliet.",
        "The chemical formula of water is H2O.",
        "There are 8 planets in the solar system.",
        "The Pacific Ocean is the largest ocean.",
    ]
    
    gold_answers_by_query = [
        ["Paris", "capital of France"],
        ["William Shakespeare", "Shakespeare"],
        ["H2O", "H2O water"],
        ["8", "eight"],
        ["Pacific Ocean", "Pacific"],
    ]
    
    return queries, passages_by_query, generated_answers, gold_answers_by_query


# ============================================================================
# STEP 2: Run the complete CP pipeline
# ============================================================================

def example_simple_rag():
    """Simple example with mocked data."""
    print("=" * 80)
    print("EXAMPLE 1: Simple RAG with mocked data")
    print("=" * 80)
    
    queries, passages, gen_answers, gold_answers = load_your_rag_data()
    
    # Run full pipeline
    results = run_cp_pipeline(
        queries=queries,
        passages_by_query=passages,
        generated_answers=gen_answers,
        gold_answers_by_query=gold_answers,
        alpha_retrieve=0.1,  # Allow 10% error in retrieval
        alpha_qa=0.1,        # Allow 10% error in QA
        qa_metric="rouge1"
    )
    
    print("\nResults:")
    print(f"  Retrieval Threshold: {results['retrieval_threshold']:.4f}")
    print(f"  QA Threshold: {results['qa_threshold']:.4f}")
    print(f"  Test Coverage: {results['test_coverage']:.4f}")
    print(f"  Metrics: {results['test_metrics']}")
    
    return results


# ============================================================================
# STEP 3: Step-by-step walkthrough (for custom workflows)
# ============================================================================

def example_step_by_step():
    """Detailed step-by-step example for custom workflows."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Step-by-step workflow")
    print("=" * 80)
    
    # Load data
    queries, passages, gen_answers, gold_answers = load_your_rag_data()
    
    # Load embedding model
    print("\n1. Loading embedding model...")
    embed_model = get_embedding_model("all-MiniLM-L6-v2")
    
    # Split into calibration and test (manually)
    print("\n2. Splitting data...")
    n = len(queries)
    cal_size = n // 2
    
    cal_queries = queries[:cal_size]
    cal_passages = passages[:cal_size]
    cal_gen_answers = gen_answers[:cal_size]
    cal_gold_answers = gold_answers[:cal_size]
    
    test_queries = queries[cal_size:]
    test_passages = passages[cal_size:]
    test_gen_answers = gen_answers[cal_size:]
    test_gold_answers = gold_answers[cal_size:]
    
    # Compute scores on calibration set
    print("\n3. Computing scores on calibration set...")
    cal_ret_scores = []
    cal_qa_scores = []
    for q, p, gen_a, gold_a in zip(cal_queries, cal_passages, cal_gen_answers, cal_gold_answers):
        ret_scores = compute_retrieval_scores(q, p, embed_model)
        qa_score = compute_qa_score(gen_a, gold_a)
        cal_ret_scores.append(ret_scores.tolist())
        cal_qa_scores.append(qa_score)
        print(f"  Q: {q[:40]}... | Ret: {max(ret_scores):.3f} | QA: {qa_score:.3f}")
    
    # Calibrate thresholds
    print("\n4. Calibrating thresholds...")
    retrieved_thr, qa_thr = calibrate_thresholds(
        cal_ret_scores, 
        [[s] for s in cal_qa_scores],
        alpha_retrieve=0.1,
        alpha_qa=0.1
    )
    print(f"  Retrieval Threshold: {retrieved_thr:.4f}")
    print(f"  QA Threshold: {qa_thr:.4f}")
    
    # Compute scores on test set
    print("\n5. Computing scores on test set...")
    test_ret_scores = []
    test_qa_scores = []
    for q, p, gen_a, gold_a in zip(test_queries, test_passages, test_gen_answers, test_gold_answers):
        ret_scores = compute_retrieval_scores(q, p, embed_model)
        qa_score = compute_qa_score(gen_a, gold_a)
        test_ret_scores.append(ret_scores.tolist())
        test_qa_scores.append(qa_score)
        print(f"  Q: {q[:40]}... | Ret: {max(ret_scores):.3f} | QA: {qa_score:.3f}")
    
    # Check coverage
    print("\n6. Checking coverage on test set...")
    coverages, coverage_rate = check_coverage_batch(
        test_ret_scores, test_qa_scores, retrieved_thr, qa_thr
    )
    
    print(f"\nTest Coverage: {coverage_rate:.4f}")
    for i, (q, cov) in enumerate(zip(test_queries, coverages)):
        status = "✓ COVERED" if cov else "✗ NOT COVERED"
        print(f"  [{i}] {q[:50]}... {status}")
    
    return {
        "coverage": coverage_rate,
        "retrieval_threshold": retrieved_thr,
        "qa_threshold": qa_thr
    }


# ============================================================================
# STEP 4: Minimal example (if you just want the basics)
# ============================================================================

def example_minimal():
    """Minimal working example - just the essentials."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Minimal example")
    print("=" * 80)
    
    # Mock data
    query = "What is Python?"
    passages = ["Python is a programming language.", "Python is also a snake."]
    gen_answer = "Python is a programming language."
    gold_answers = ["Python is a programming language", "a programming language"]
    
    # Load model
    embed_model = get_embedding_model()
    
    # Get scores
    ret_scores = compute_retrieval_scores(query, passages, embed_model)
    qa_score = compute_qa_score(gen_answer, gold_answers)
    
    print(f"Query: {query}")
    print(f"Retrieval scores: {ret_scores}")
    print(f"Best retrieval score: {max(ret_scores):.4f}")
    print(f"QA score: {qa_score:.4f}")
    
    # Simple rule
    retrieved_thr = 0.5
    qa_thr = 0.3
    
    retrieved_ok = max(ret_scores) >= retrieved_thr
    qa_ok = qa_score >= qa_thr
    covered = retrieved_ok and qa_ok
    
    print(f"\nThresholds: retrieval={retrieved_thr}, qa={qa_thr}")
    print(f"Retrieval OK: {retrieved_ok}")
    print(f"QA OK: {qa_ok}")
    print(f"COVERED: {covered}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n🚀 Conformal Prediction for RAG - Examples\n")
    
    # Run all examples
    example_simple_rag()
    example_step_by_step()
    example_minimal()
    
    print("\n" + "=" * 80)
    print("✅ All examples completed!")
    print("=" * 80)
    print("\nTo use in your own project:")
    print("1. Import: from misc.conformal_prediction_utils import *")
    print("2. Load your RAG data (queries, passages, answers)")
    print("3. Call: results = run_cp_pipeline(...)")
    print("4. Or use individual functions for custom workflows")
