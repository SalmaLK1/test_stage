import os
import ssl
import urllib3

# Disable SSL verification warnings and verification before any network calls
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"]="4,5,6,7"
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


# Disable SSL warning
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
ssl._create_default_https_context = ssl._create_unverified_context

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from misc import utils
from rouge_score import rouge_scorer
import random
import numpy as np
import torch
import argparse
torch.set_grad_enabled(False)
from misc.pac_utils import find_maximum_train_error_allow
import time
import json
from misc import tasks
from tqdm import tqdm
from skopt.space import Real
from skopt import gp_minimize
from skopt.utils import use_named_args
import multiprocessing
from multiprocessing import Value
import run.traq.traq_chatgpt as traq_chatgpt
import pickle

# Now import sentence transformers after SSL is disabled
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances

def write_list(a_list, file_name):
    # store list in binary file so 'wb' mode
    with open(file_name, 'wb') as fp:
        pickle.dump(a_list, fp)
        print('Done writing list into a binary file')
def read_list(file_name):
    # for reading also binary mode is important
    with open(file_name, 'rb') as fp:
        n_list = pickle.load(fp)
        return n_list

def get_data_dir():
    """Get the absolute path to the collected_data directory."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(script_dir, '../../collected_data'))


def read_chatgpt_results(task, dir=None):
    if dir is None:
        dir = get_data_dir()
    else:
        dir = os.path.abspath(dir)  # Ensure absolute path
    
    retrieved_scores = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_retrieved_scores_{task}.p'))
    retrieved_true_scores = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_retrieved_true_scores_{task}.p'))
    queries = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_queries_{task}.p'))
    answers = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_answers_{task}.p'))
    chatgpt_true_scores = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_true_scores_{task}.p'))
    chatgpt_answers = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_answers_{task}.p'))
    chatgpt_passages = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_passages_{task}.p'))
    chatgpt_semantics = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_semantics_{task}.p'))
    chatgpt_occurances = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_occurances_{task}.p'))
    chatgpt_semantic_ids = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_semantic_ids_{task}.p'))
    chatgpt_probs = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_probs_{task}.p'))
    feasibilities = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_feasibilities_{task}.p'))

    retrieved_scores_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_retrieved_scores_unc_{task}.p'))
    retrieved_true_scores_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_retrieved_true_scores_unc_{task}.p'))
    queries_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_queries_unc_{task}.p'))
    answers_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_answers_unc_{task}.p'))
    passages_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_passages_unc_{task}.p'))
    chatgpt_true_scores_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_true_scores_unc_{task}.p'))
    chatgpt_answers_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_answers_unc_{task}.p'))
    chatgpt_occurances_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_occurances_unc_{task}.p'))
    chatgpt_semantic_ids_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_semantic_ids_unc_{task}.p'))
    chatgpt_probs_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_probs_unc_{task}.p'))

    return feasibilities, retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc

def coverage(
        retrieved_true_scores_list, opensource_true_scores_list,
        retrieved_thr, qa_thr):

    chatgpt_occurances = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_occurances_{task}.p'))
    chatgpt_semantic_ids = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_semantic_ids_{task}.p'))
    chatgpt_probs = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_probs_{task}.p'))
    feasibilities = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_feasibilities_{task}.p'))

    retrieved_scores_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_retrieved_scores_unc_{task}.p'))
    retrieved_true_scores_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_retrieved_true_scores_unc_{task}.p'))
    queries_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_queries_unc_{task}.p'))
    answers_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_answers_unc_{task}.p'))
    passages_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_passages_unc_{task}.p'))
    chatgpt_true_scores_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_true_scores_unc_{task}.p'))
    chatgpt_answers_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_answers_unc_{task}.p'))
    chatgpt_occurances_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_occurances_unc_{task}.p'))
    chatgpt_semantic_ids_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_semantic_ids_unc_{task}.p'))
    chatgpt_probs_unc = traq_chatgpt.read_list(os.path.join(dir, f'chatgpt_probs_unc_{task}.p'))

    return feasibilities, retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc

def coverage(
        retrieved_true_scores_list, opensource_true_scores_list,
        retrieved_thr, qa_thr):

    includes = []
    for idx, (retrieved_true_score, opensource_true_score) in enumerate(zip(retrieved_true_scores_list, opensource_true_scores_list)):
#         if idx > 20:
        opensource_true_score = np.max(opensource_true_score)
        include = True if (retrieved_true_score >= retrieved_thr and 
                        opensource_true_score >= qa_thr) \
                    else False
        includes.append(include)
    return includes

def run(i, shared_includes, shared_semantic_counts, shared_entropy, retrieved_thr, chatgpt_qa_thr, test_queries_list,
        test_retrieved_scores_list, test_answers_list, \
        test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster=True, kernel=40, verbose=True):
    """
    Same selection logic as the authors' evaluate/run function:
    1) apply retrieval threshold
    2) apply QA/semantic probability threshold
    3) compute coverage with ROUGE
    4) compute AverageSemantic with unique retained answers, as in the original code

    Added only:
    - entropy over the retained semantic cluster probabilities.
    We do NOT re-cluster here, to keep the authors' pipeline unchanged.
    """
    includes = []
    semantic_counts = []
    entropy_values = []

    for idx, (query_tmp, retrieved_scores_tmp, answers_tmp,
              chatgpt_semantic_ids_tmp, chatgpt_probs_tmp) in tqdm(
            enumerate(zip(
                test_queries_list[i],
                test_retrieved_scores_list[i],
                test_answers_list[i],
                test_chatgpt_semantic_ids_list[i],
                test_chatgpt_probs_list[i])),
            total=len(test_retrieved_scores_list[i])):

        include = False
        semantics = []
        retained_cluster_probs = {}

        for passage_idx, (retrieved_score, semantic_set_ids, probs) in enumerate(
                zip(retrieved_scores_tmp, chatgpt_semantic_ids_tmp, chatgpt_probs_tmp)):

            if retrieved_score < retrieved_thr:
                continue

            for predicted_answer in semantic_set_ids.keys():
                concept_id = semantic_set_ids[predicted_answer]
                prob = float(probs[concept_id])

                if prob >= chatgpt_qa_thr:
                    semantics.append(predicted_answer)

                    # concept_id is local to a retrieved passage/generation group.
                    # We include passage_idx to avoid merging unrelated cluster 0 from different passages.
                    cluster_key = (passage_idx, int(concept_id))
                    retained_cluster_probs[cluster_key] = max(
                        retained_cluster_probs.get(cluster_key, 0.0),
                        prob
                    )

                    # Coverage check kept exactly in the spirit of the original code
                    if include is False:
                        for answer_tmp in answers_tmp:
                            scores = scorer.score(answer_tmp, predicted_answer)
                            rouge_score = scores['rouge1'][2]
                            if rouge_score >= 0.3:
                                include = True
                                break

        if cluster:
            unique_generated_texts, item_occurance = utils.unique_items(semantics)
            semantic_counts.append(len(unique_generated_texts))
        else:
            semantic_counts.append(len(semantics))

        entropy_values.append(semantic_entropy(list(retained_cluster_probs.values())))
        includes.append(include)

    shared_includes.value += np.sum(includes)
    shared_semantic_counts.value += np.sum(semantic_counts)
    shared_entropy.value += np.sum(entropy_values)


def evaluate(
        test_retrieved_scores,
        test_queries, test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        retrieved_thr, chatgpt_qa_thr, scorer, embedding_model,
        cluster=True, kernel=40, verbose=True):
    
    length = len(test_retrieved_scores)
    lens = np.linspace(0, length, kernel+1)
    test_queries_list = [test_queries[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_retrieved_scores_list = [test_retrieved_scores[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_semantic_ids_list = [test_chatgpt_semantic_ids[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_probs_list = [test_chatgpt_probs[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_answers_list = [test_answers[int(lens[i]):int(lens[i+1])] for i in range(kernel)]

    processes = []
    shared_includes = Value('f', 0.0)
    shared_semantic_counts = Value('f', 0.0)
    shared_entropy = Value('f', 0.0)

    for i in range(0, kernel):
        p = multiprocessing.Process(target=run, 
                       args=(
                            i, shared_includes, shared_semantic_counts, shared_entropy, retrieved_thr, chatgpt_qa_thr, test_queries_list, test_retrieved_scores_list, test_answers_list, \
                            test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster, kernel, verbose))
        processes.append(p)
        p.start()

    for process in processes:
        process.join()
    
    return shared_includes.value/length, 0.0, shared_semantic_counts.value/length, shared_entropy.value/length

def run_vanila(i, shared_includes, shared_semantic_counts, shared_entropy, test_queries_list,
        test_retrieved_scores_list, test_answers_list, \
        test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster=True, kernel=40, verbose=True):
    """
    Vanilla baseline with entropy added as a reported metric.
    The original vanilla selection logic is preserved: it uses the first retrieved item and does not threshold.
    """
    includes = []
    semantic_counts = []
    entropy_values = []

    for idx, (query_tmp, retrieved_scores_tmp, answers_tmp,
              chatgpt_semantic_ids_tmp, chatgpt_probs_tmp) in tqdm(
            enumerate(zip(
                test_queries_list[i],
                test_retrieved_scores_list[i],
                test_answers_list[i],
                test_chatgpt_semantic_ids_list[i],
                test_chatgpt_probs_list[i])),
            total=len(test_retrieved_scores_list[i])):

        include = False
        semantics = []
        retained_cluster_probs = {}

        for passage_idx, (retrieved_score, semantic_set_ids, probs) in enumerate(
                zip(retrieved_scores_tmp, chatgpt_semantic_ids_tmp, chatgpt_probs_tmp)):

            for predicted_answer in semantic_set_ids.keys():
                concept_id = semantic_set_ids[predicted_answer]
                prob = float(probs[concept_id])

                semantics.append(predicted_answer)

                cluster_key = (passage_idx, int(concept_id))
                retained_cluster_probs[cluster_key] = max(
                    retained_cluster_probs.get(cluster_key, 0.0),
                    prob
                )

                if include is False:
                    for answer_tmp in answers_tmp:
                        scores = scorer.score(answer_tmp, predicted_answer)
                        rouge_score = scores['rouge1'][2]
                        if rouge_score >= 0.3:
                            include = True
                            break
            break

        if cluster:
            unique_generated_texts, item_occurance = utils.unique_items(semantics)
            semantic_counts.append(len(unique_generated_texts))
        else:
            semantic_counts.append(len(semantics))

        entropy_values.append(semantic_entropy(list(retained_cluster_probs.values())))
        includes.append(include)

    shared_includes.value += np.sum(includes)
    shared_semantic_counts.value += np.sum(semantic_counts)
    shared_entropy.value += np.sum(entropy_values)


def evaluate_vanila(
        test_retrieved_scores, 
        test_queries, test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        scorer, embedding_model,
        cluster=True, kernel=40, verbose=True):
    
    length = len(test_retrieved_scores)
    lens = np.linspace(0, length, kernel+1)
    test_queries_list = [test_queries[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_retrieved_scores_list = [test_retrieved_scores[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_semantic_ids_list = [test_chatgpt_semantic_ids[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_probs_list = [test_chatgpt_probs[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_answers_list = [test_answers[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    
    processes = []
    shared_includes = Value('f', 0.0)
    shared_semantic_counts = Value('f', 0.0)
    shared_entropy = Value('f', 0.0)

    for i in range(0, kernel):
        p = multiprocessing.Process(target=run_vanila, 
                       args=(
                            i, shared_includes, shared_semantic_counts, shared_entropy, test_queries_list, test_retrieved_scores_list, test_answers_list, \
                            test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster, kernel, verbose))
        processes.append(p)
        p.start()

    for process in processes:
        process.join()

    return shared_includes.value/length, 0.0, shared_semantic_counts.value/length, shared_entropy.value/length



w1 = Real(name='w1', low=0.0, high=1.0)
w2 = Real(name='w2', low=0.0, high=1.0)

def softmax(vec):
    nom = np.exp(vec - np.mean(vec))
    return nom / np.sum(nom)

# Gather the search-space dimensions in a list.
dimensions = [w1, w2]

"""
Weight Bonf module
"""
w1 = Real(name='w1', low=0.0, high=1.0)
w2 = Real(name='w2', low=0.0, high=1.0)

# Gather the search-space dimensions in a list.
dimensions = [w1, w2]

@use_named_args(dimensions=dimensions)
def objective(w1, w2):
    weights = softmax(np.array([w1, w2]))
    alpha_retrieve = alpha * weights[0]
    alpha_qa = alpha * weights[1]
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
    results = evaluate(cal_second_retrieved_scores, cal_second_queries, 
                       cal_second_answers, cal_second_chatgpt_answers, \
                       cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs, 
                       retrieved_thr, chatgpt_qa_thr, scorer=scorer, embedding_model=embedding_model,
                       cluster=True)
    coverage = np.mean(results[0])
    average_answer = np.mean(results[1])
    average_semantic = np.mean(results[2])
    return average_semantic

@use_named_args(dimensions=dimensions)
def objective_pac(w1, w2):
    weights = softmax(np.array([w1, w2]))
    alpha_retrieve = alpha * weights[0]
    alpha_qa = alpha * weights[1]
    alpha_retrieve_pac = find_maximum_train_error_allow(alpha_retrieve, delta/2.0, len(cal_first_indices))
    alpha_qa_pac = find_maximum_train_error_allow(alpha_qa, delta/2.0, len(cal_first_indices))

    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve_pac)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa_pac)
    results = evaluate(cal_second_retrieved_scores, cal_second_queries, 
                       cal_second_answers, cal_second_chatgpt_answers, \
                       cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs, 
                       retrieved_thr, chatgpt_qa_thr, scorer=scorer, embedding_model=embedding_model,
                       cluster=True)
    coverage = np.mean(results[0])
    average_answer = np.mean(results[1])
    average_semantic = np.mean(results[2])
    return average_semantic

def semantic_entropy(cluster_probs):
    """
    Compute entropy of a probability distribution over retained semantic clusters.

    Important:
    - The input can be a subset of cluster probabilities retained after thresholding.
    - Therefore, we normalize before computing entropy.
    """
    cluster_probs = np.array(cluster_probs, dtype=float)
    cluster_probs = cluster_probs[cluster_probs > 0]

    if len(cluster_probs) <= 1:
        return 0.0

    cluster_probs = cluster_probs / np.sum(cluster_probs)
    entropy = -np.sum(cluster_probs * np.log(cluster_probs))
    return float(entropy)




def normalized_semantic_entropy(cluster_probs):
    """
    Compute entropy normalized by log(K), where K is the number of retained clusters.

    This makes entropy comparable across configurations with different numbers of
    retained clusters. The value is in [0, 1] when K > 1.
    """
    cluster_probs = np.array(cluster_probs, dtype=float)
    cluster_probs = cluster_probs[cluster_probs > 0]

    k = len(cluster_probs)
    if k <= 1:
        return 0.0

    entropy = semantic_entropy(cluster_probs)
    return float(entropy / np.log(k))


def limit_top_k_passages(retrieved_scores_list, semantic_ids_list, probs_list, top_k):
    """
    Limit the number of passages per query to top-k.
    
    Args:
        retrieved_scores_list: List of retrieved scores for each query
        semantic_ids_list: List of semantic IDs for each query
        probs_list: List of probabilities for each query
        top_k: Maximum number of passages to keep per query
        
    Returns:
        Filtered versions of the three input lists
    """
    filtered_scores = []
    filtered_ids = []
    filtered_probs = []
    
    for scores, ids, probs in zip(retrieved_scores_list, semantic_ids_list, probs_list):
        # Limit to top k passages
        filtered_scores.append(scores[:top_k])
        filtered_ids.append(ids[:top_k])
        filtered_probs.append(probs[:top_k])
    
    return filtered_scores, filtered_ids, filtered_probs


def compute_embedding_similarity_matrix(answers, embedding_model):
    """
    Build a symmetric cosine-similarity matrix from sentence embeddings.

    If embeddings are normalized, then sim(i, j) = e_i^T e_j.
    """
    unique_answers, _ = utils.unique_items(answers)
    n = len(unique_answers)

    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if n == 1:
        return np.ones((1, 1), dtype=np.float32)

    embeddings = embedding_model.encode(
        unique_answers,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    similarity_matrix = embeddings @ embeddings.T
    np.fill_diagonal(similarity_matrix, 1.0)
    return similarity_matrix.astype(np.float32)


def pairwise_mse_loss(S_nli, S_emb):
    """Mean squared error between two similarity matrices."""
    S_nli = np.asarray(S_nli, dtype=np.float64)
    S_emb = np.asarray(S_emb, dtype=np.float64)
    return float(np.mean((S_nli - S_emb) ** 2))


def rowwise_kl_divergence(S_nli, S_emb, eps=1e-12):
    """KL divergence between row-normalized similarity matrices."""
    S_nli = np.asarray(S_nli, dtype=np.float64)
    S_emb = np.asarray(S_emb, dtype=np.float64)

    p = S_nli / (S_nli.sum(axis=1, keepdims=True) + eps)
    q = S_emb / (S_emb.sum(axis=1, keepdims=True) + eps)

    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)

    return float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=1)))


def compute_nli_similarity_matrix(question, answers, tokenizer, model):
    """
    Build a symmetric NLI similarity matrix for a list of answers.
    """
    unique_answers, _ = utils.unique_items(answers)
    n = len(unique_answers)

    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if n == 1:
        return np.ones((1, 1), dtype=np.float32)

    similarity_matrix = np.eye(n, dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            answer_i = unique_answers[i]
            answer_j = unique_answers[j]

            inputs = tokenizer(
                answer_i,
                answer_j,
                return_tensors="pt",
                truncation=True,
                padding=True,
            ).to(model.device)

            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
            forward = probs[0, 2].item()

            inputs_rev = tokenizer(
                answer_j,
                answer_i,
                return_tensors="pt",
                truncation=True,
                padding=True,
            ).to(model.device)

            with torch.no_grad():
                logits_rev = model(**inputs_rev).logits
                probs_rev = torch.softmax(logits_rev, dim=-1)
            backward = probs_rev[0, 2].item()

            similarity = min(float(forward), float(backward))
            similarity_matrix[i, j] = similarity
            similarity_matrix[j, i] = similarity

    return similarity_matrix


def compare_semantic_spaces(question, answers, nli_tokenizer=None, nli_model=None,
                           embedding_model=None, return_matrices=True):
    """
    Compare the semantic structure induced by NLI versus embeddings using the
    same answer set.
    """
    unique_answers, _ = utils.unique_items(answers)
    result = {
        "answers": answers,
        "unique_answers": unique_answers,
        "S_nli": None,
        "S_emb": None,
        "mse": None,
        "kl_divergence": None,
    }

    if nli_tokenizer is not None and nli_model is not None and len(unique_answers) > 0:
        result["S_nli"] = compute_nli_similarity_matrix(
            question, unique_answers, nli_tokenizer, nli_model
        )

    if embedding_model is not None and len(unique_answers) > 0:
        result["S_emb"] = compute_embedding_similarity_matrix(
            unique_answers, embedding_model
        )

    if result["S_nli"] is not None and result["S_emb"] is not None:
        result["mse"] = pairwise_mse_loss(result["S_nli"], result["S_emb"])
        result["kl_divergence"] = rowwise_kl_divergence(result["S_nli"], result["S_emb"])

    if not return_matrices:
        result["S_nli"] = None
        result["S_emb"] = None

    return result


def compute_semantic_clusterring(embedding_model, question, answers):
    """
    Compute semantic clustering using embedding-based approach with DBSCAN.
    
    Args:
        embedding_model: SentenceTransformer model for embeddings
        question: The query/question string
        answers: List of answer strings to cluster
        
    Returns:
        semantic_set_ids: Dictionary mapping answer -> cluster id
        semantic_probs: Probability distribution over clusters
        item_occurance: Count of answers in each cluster
    """
    assert embedding_model is not None, "embedding_model must not be None"

    # Filter out non-unique answers
    unique_generated_texts, item_occurance = utils.unique_items(answers)

    if len(unique_generated_texts) == 0:
        return {}, np.array([]), item_occurance

    if len(unique_generated_texts) == 1:
        return {unique_generated_texts[0]: 0}, np.array([1.0]), item_occurance

    print("✅ USING EMBEDDING CLUSTERING")

    answer_embeddings = embedding_model.encode(
        unique_generated_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    distances = cosine_distances(answer_embeddings)
    clustering = DBSCAN(eps=0.3, min_samples=1, metric='precomputed')
    cluster_labels = clustering.fit_predict(distances)

    semantic_set_ids = {
        answer: int(cluster_id)
        for answer, cluster_id in zip(unique_generated_texts, cluster_labels)
    }

    cluster_counts = {}
    for answer in unique_generated_texts:
        cluster_id = semantic_set_ids[answer]
        count = int(item_occurance[answer]) if not isinstance(item_occurance[answer], int) else item_occurance[answer]
        cluster_counts[cluster_id] = cluster_counts.get(cluster_id, 0) + count

    total_count = sum(cluster_counts.values())
    semantic_probs = np.zeros(len(cluster_counts))
    for cluster_id, count in cluster_counts.items():
        semantic_probs[cluster_id] = count / total_count

    return semantic_set_ids, semantic_probs, item_occurance


def evaluate_entropy_diagnostic_single_process(
        eval_retrieved_scores,
        eval_queries,
        eval_answers,
        eval_chatgpt_semantic_ids,
        eval_chatgpt_probs,
        retrieved_thr,
        chatgpt_qa_thr,
        scorer):
    """
    Diagnostic evaluation for fixed (w1, w2) configurations.

    The selection logic is kept in the authors' spirit:
    retrieval threshold -> QA threshold -> retained answers -> AverageSemantic.

    Important distinction:
    - average_semantic / average_unique_answers follows the original code style:
      number of unique retained answer strings.
    - average_retained_clusters counts the number of retained semantic clusters.
    - average_entropy and average_normalized_entropy analyze how the retained
      cluster probabilities are distributed.
    """
    includes = []
    unique_answer_counts = []
    entropy_values = []
    normalized_entropy_values = []
    retained_cluster_counts = []

    for query_tmp, retrieved_scores_tmp, answers_tmp, semantic_ids_tmp, probs_tmp in zip(
            eval_queries,
            eval_retrieved_scores,
            eval_answers,
            eval_chatgpt_semantic_ids,
            eval_chatgpt_probs):

        include = False
        retained_answers = []
        retained_cluster_probs = {}

        for passage_idx, (retrieved_score, semantic_set_ids, probs) in enumerate(
                zip(retrieved_scores_tmp, semantic_ids_tmp, probs_tmp)):

            if retrieved_score < retrieved_thr:
                continue

            for predicted_answer in semantic_set_ids.keys():
                concept_id = semantic_set_ids[predicted_answer]
                prob = float(probs[concept_id])

                if prob >= chatgpt_qa_thr:
                    retained_answers.append(predicted_answer)

                    # concept_id is local to one retrieved passage/generation group.
                    # Including passage_idx prevents merging unrelated cluster 0 values
                    # coming from different passages.
                    cluster_key = (passage_idx, int(concept_id))
                    retained_cluster_probs[cluster_key] = max(
                        retained_cluster_probs.get(cluster_key, 0.0),
                        prob
                    )

                    if include is False:
                        for answer_tmp in answers_tmp:
                            scores = scorer.score(answer_tmp, predicted_answer)
                            rouge_score = scores['rouge1'][2]
                            if rouge_score >= 0.3:
                                include = True
                                break

        unique_generated_texts, _ = utils.unique_items(retained_answers)
        cluster_prob_values = list(retained_cluster_probs.values())

        includes.append(include)
        unique_answer_counts.append(len(unique_generated_texts))
        retained_cluster_counts.append(len(retained_cluster_probs))
        entropy_values.append(semantic_entropy(cluster_prob_values))
        normalized_entropy_values.append(normalized_semantic_entropy(cluster_prob_values))

    return {
        "coverage": float(np.mean(includes)),
        "average_semantic": float(np.mean(unique_answer_counts)),
        "average_semantic_authors": float(np.mean(unique_answer_counts)),
        "average_unique_answers": float(np.mean(unique_answer_counts)),
        "average_retained_clusters": float(np.mean(retained_cluster_counts)),
        "average_entropy": float(np.mean(entropy_values)),
        "average_normalized_entropy": float(np.mean(normalized_entropy_values)),
        "percent_multiple_clusters": float(100.0 * np.mean(np.array(retained_cluster_counts) > 1)),
        "min_entropy": float(np.min(entropy_values)) if len(entropy_values) > 0 else 0.0,
        "max_entropy": float(np.max(entropy_values)) if len(entropy_values) > 0 else 0.0,
        "min_normalized_entropy": float(np.min(normalized_entropy_values)) if len(normalized_entropy_values) > 0 else 0.0,
        "max_normalized_entropy": float(np.max(normalized_entropy_values)) if len(normalized_entropy_values) > 0 else 0.0,
    }

def run_fixed_entropy_diagnostic():
    """
    Test the three fixed configurations requested by the supervisor.

    To preserve the authors' idea, w1 and w2 are treated exactly like the optimizer variables:
    effective_weights = softmax([w1, w2]).
    """
    fixed_configs = [
        ("Config 1", 0.2, 0.8),
        ("Config 2", 0.5, 0.5),
        ("Config 3", 0.8, 0.2),
        ("Config 5", 0.9, 0.1),
        ("Config 6", 0.1, 0.9),
        ("Config 8", 0.3, 0.7),
        ("Config 9", 0.4, 0.6),
        ("Config 11", 0.6, 0.4),
        ("Config 12", 0.7, 0.3)
    ]

    diagnostic_rows = []

    print("\n==============================")
    print("ENTROPY DIAGNOSTIC - fixed configs")
    print("==============================")
    print("Note: weights are passed through softmax, as in the authors' objective.")

    for config_name, w1_fixed, w2_fixed in fixed_configs:
        effective_weights = softmax(np.array([w1_fixed, w2_fixed]))

        alpha_retrieve = alpha * effective_weights[0]
        alpha_qa = alpha * effective_weights[1]

        retrieved_thr = utils.compute_threshold(
            cal_first_retrieved_true_scores,
            alpha=alpha_retrieve
        )

        cal_first_scores = []
        for scores in cal_first_chatgpt_true_scores:
            cal_first_scores.append(np.max(scores))

        chatgpt_qa_thr = utils.compute_threshold(
            cal_first_scores,
            alpha=alpha_qa
        )

        metrics = evaluate_entropy_diagnostic_single_process(
            cal_second_retrieved_scores,
            cal_second_queries,
            cal_second_answers,
            cal_second_chatgpt_semantic_ids,
            cal_second_chatgpt_probs,
            retrieved_thr,
            chatgpt_qa_thr,
            scorer=scorer
        )

        row = {
            "config": config_name,
            "raw_w1": float(w1_fixed),
            "raw_w2": float(w2_fixed),
            "effective_weight_retrieve": float(effective_weights[0]),
            "effective_weight_qa": float(effective_weights[1]),
            "alpha_retrieve": float(alpha_retrieve),
            "alpha_qa": float(alpha_qa),
            "retrieved_thr": float(retrieved_thr),
            "qa_thr": float(chatgpt_qa_thr),
            **metrics
        }

        diagnostic_rows.append(row)

        print(f"\n{config_name}")
        print(f"raw weights: ({w1_fixed}, {w2_fixed})")
        print(f"effective weights after softmax: ({float(effective_weights[0]):.4f}, {float(effective_weights[1]):.4f})")
        print(f"alpha_retrieve: {float(alpha_retrieve):.6f}")
        print(f"alpha_qa: {float(alpha_qa):.6f}")
        print(f"retrieved_thr: {float(retrieved_thr)}")
        print(f"qa_thr: {float(chatgpt_qa_thr)}")
        print(f"Coverage: {metrics['coverage']}")
        print(f"AverageSemantic (authors / unique answers): {metrics['average_semantic_authors']}")
        print(f"AverageRetainedClusters: {metrics['average_retained_clusters']}")
        print(f"AverageEntropy: {metrics['average_entropy']}")
        print(f"AverageNormalizedEntropy: {metrics['average_normalized_entropy']}")
        print(f"% questions with multiple clusters: {metrics['percent_multiple_clusters']}")

    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../collected_results"))
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "entropy_diagnostic_fixed_configs.json")
    with open(out_path, "w") as f:
        json.dump(diagnostic_rows, f, indent=4)

    print(f"\nSaved diagnostic results to: {out_path}")
    return diagnostic_rows



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='squad1', help='nq, trivia, squad1, bio, nq_fewshot')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--semantic', type=bool, default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fewshot', action='store_true')
    parser.add_argument("--collect", action="store_true")
    parser.add_argument('--subset-size', type=int, default=None, help='Use subset of N samples for faster experimentation (None=use all)')
    parser.add_argument('--top-k-values', type=str, default='5,10', help='Comma-separated top-k passage values to test (e.g., "5,10,20")')
    args = parser.parse_args()

    # Parse top-k values
    top_k_values = [int(k.strip()) for k in args.top_k_values.split(',')]
    print(f"Will test with top-k values: {top_k_values}")

    np.random.seed(args.seed)
    random.seed(args.seed)
    start = time.time()
    results_dict = {}

    print("****************************")
    print(f'Task={args.task}, Fewshot={args.fewshot}, alpha={args.alpha}, seed={args.seed}, semantic={args.semantic}')
    print("****************************")
    if args.fewshot:
        results_dict["task"] = "fewshot"
    else:
        results_dict["task"] = args.task
    results_dict["alpha"] = args.alpha
    results_dict["seed"] = args.seed
    results_dict["semantic"] = args.semantic
    alpha = args.alpha
    seed = args.seed
    task = args.task
    # semantic = args.semantic
    semantic = True

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                            use_stemmer=True)
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✅ USING EMBEDDINGS")

    if args.fewshot:
        feasibilities, retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc = \
            read_chatgpt_results("nq_fewshot")
    else:

        feasibilities, retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc = \
        read_chatgpt_results(task)
    dataset_dpr = tasks.RQA_dpr(task)
    elements = dataset_dpr.elements
    all_queries = [element['question'] for element in elements]
    answers = []
    for query in queries:
        idx = all_queries.index(query)
        answers.append(elements[idx]['answers'])

    answers_semantic = []
    for true_score, scores, returned_answers in zip(retrieved_true_scores, retrieved_scores, chatgpt_answers):
        idx = list(scores).index(true_score)
        tmp = returned_answers[idx]
        answers_semantic.append(tmp)
    
    if args.collect:
        chatgpt_true_scores_semantic = []
        skip = []
        for idx, [query_tmp, true_answer, generated_answer] in tqdm(enumerate(zip(queries, answers, answers_semantic)), total=len(queries)):
            prompt = utils.get_prompt_template(query_tmp, "", task="Natural Questions")
            semantic_set_ids, semantic_probs, item_occurance = \
                compute_semantic_clusterring(
                    embedding_model,
                    query_tmp, generated_answer)
            true_scores, matched_answer, semantics = utils.processing_answers(
                semantic_set_ids, semantic_probs, 
                item_occurance, true_answer, scorer,
                threshold=0.3
            )
            if len(true_scores) == 0:
                print(idx)
                skip.append(idx)
                continue
            chatgpt_true_scores_semantic.append(true_scores)
        answers_semantic = []
        for idx, answer in enumerate(answers):
            if idx in skip:
                continue
            answers_semantic.append(answer)
        write_list(answers_semantic, f'chatgpt_true_answers_{task}_semantic.p')

        occurances_semantic = []
        semantic_ids_semantic = []
        probs_semantic = []
        for idx, [query_tmp, generated_answers] in tqdm(enumerate(zip(queries, chatgpt_answers)), total=len(queries)):
            if idx in skip:
                continue
            probs_tmp = []
            answers_tmp = []
            semantic_id_tmp = []
            occurance_tmp = []
            semantic_tmp = []
            for generated_answer in generated_answers:
                prompt = utils.get_prompt_template(query_tmp, "", task="Natural Questions")
                semantic_set_ids, semantic_probs, item_occurance = \
                    compute_semantic_clusterring(
                    embedding_model,
                    query_tmp,
                    generated_answer)
                probs_tmp.append(semantic_probs)
                occurance_tmp.append(item_occurance)
                semantic_id_tmp.append(semantic_set_ids)
            occurances_semantic.append(occurance_tmp)
            semantic_ids_semantic.append(semantic_id_tmp)
            probs_semantic.append(probs_tmp)
        
            if idx % 10 == 0:
                write_list(chatgpt_true_scores_semantic, f'chatgpt_true_scores_{task}_semantic.p')
                write_list(occurances_semantic, f'chatgpt_occurances_{task}_semantic.p')
                write_list(semantic_ids_semantic, f'chatgpt_semantic_ids_{task}_semantic.p')
                write_list(probs_semantic, f'chatgpt_probs_{task}_semantic.p')

        write_list(chatgpt_true_scores_semantic, f'chatgpt_true_scores_{task}_semantic.p')
        write_list(occurances_semantic, f'chatgpt_occurances_{task}_semantic.p')
        write_list(semantic_ids_semantic, f'chatgpt_semantic_ids_{task}_semantic.p')
        write_list(probs_semantic, f'chatgpt_probs_{task}_semantic.p')

    data_dir = get_data_dir()
    chatgpt_true_scores = traq_chatgpt.read_list(os.path.join(data_dir, f'chatgpt_true_scores_{task}_semantic.p'))
    chatgpt_answers_occurances = traq_chatgpt.read_list(os.path.join(data_dir, f'chatgpt_occurances_{task}_semantic.p'))
    chatgpt_semantic_ids = traq_chatgpt.read_list(os.path.join(data_dir, f'chatgpt_semantic_ids_{task}_semantic.p'))
    chatgpt_probs = traq_chatgpt.read_list(os.path.join(data_dir, f'chatgpt_probs_{task}_semantic.p'))
    answers = traq_chatgpt.read_list(os.path.join(data_dir, f'chatgpt_true_answers_{task}_semantic.p'))

    # Apply subset slicing if requested
    if args.subset_size is not None and args.subset_size > 0:
        N = min(args.subset_size, len(retrieved_true_scores))
        print(f"Running on subset of size {N}")
        
        queries = queries[:N]
        answers = answers[:N]
        retrieved_scores = retrieved_scores[:N]
        retrieved_true_scores = retrieved_true_scores[:N]
        chatgpt_answers = chatgpt_answers[:N]
        chatgpt_true_scores = chatgpt_true_scores[:N]
        chatgpt_semantic_ids = chatgpt_semantic_ids[:N]
        chatgpt_probs = chatgpt_probs[:N]

    indices = np.arange(len(retrieved_true_scores))
    random.shuffle(indices)
    cal_first_indices = indices[:int(len(indices) * 0.3)]
    cal_second_indices = indices[int(len(indices) * 0.3) : int(len(indices) * 0.6)]
    test_indices = indices[int(len(indices) * 0.6):]

    cal_first_retrieved_true_scores = utils.split(retrieved_true_scores, cal_first_indices)
    cal_second_retrieved_true_scores = utils.split(retrieved_true_scores, cal_second_indices)
    test_retrieved_true_scores = utils.split(retrieved_true_scores, test_indices)

    cal_first_chatgpt_true_scores = utils.split(chatgpt_true_scores, cal_first_indices)
    cal_second_chatgpt_true_scores = utils.split(chatgpt_true_scores, cal_second_indices)
    test_chatgpt_true_scores = utils.split(chatgpt_true_scores, test_indices)

    cal_first_retrieved_scores = utils.split(retrieved_scores, cal_first_indices)
    cal_second_retrieved_scores = utils.split(retrieved_scores, cal_second_indices)
    test_retrieved_scores = utils.split(retrieved_scores, test_indices)

    cal_first_chatgpt_occurances = utils.split(chatgpt_occurances, cal_first_indices)
    cal_second_chatgpt_occurances = utils.split(chatgpt_occurances, cal_second_indices)
    test_chatgpt_occurances = utils.split(chatgpt_occurances, test_indices)

    cal_first_chatgpt_semantic_ids = utils.split(chatgpt_semantic_ids, cal_first_indices)
    cal_second_chatgpt_semantic_ids = utils.split(chatgpt_semantic_ids, cal_second_indices)
    test_chatgpt_semantic_ids = utils.split(chatgpt_semantic_ids, test_indices)

    cal_first_chatgpt_probs = utils.split(chatgpt_probs, cal_first_indices)
    cal_second_chatgpt_probs = utils.split(chatgpt_probs, cal_second_indices)
    test_chatgpt_probs = utils.split(chatgpt_probs, test_indices)

    cal_first_queries = utils.split(queries, cal_first_indices)
    cal_second_queries = utils.split(queries, cal_second_indices)
    test_queries = utils.split(queries, test_indices)

    cal_first_chatgpt_answers = utils.split(chatgpt_answers, cal_first_indices)
    cal_second_chatgpt_answers = utils.split(chatgpt_answers, cal_second_indices)
    test_chatgpt_answers = utils.split(chatgpt_answers, test_indices)

    cal_first_answers = utils.split(answers, cal_first_indices)
    cal_second_answers = utils.split(answers, cal_second_indices)
    test_answers = utils.split(answers, test_indices)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                       use_stemmer=True)

    # Store original split data for multiple top-k experiments
    original_cal_first_retrieved_scores = cal_first_retrieved_scores
    original_cal_second_retrieved_scores = cal_second_retrieved_scores
    original_test_retrieved_scores = test_retrieved_scores
    original_cal_first_chatgpt_semantic_ids = cal_first_chatgpt_semantic_ids
    original_cal_second_chatgpt_semantic_ids = cal_second_chatgpt_semantic_ids
    original_test_chatgpt_semantic_ids = test_chatgpt_semantic_ids
    original_cal_first_chatgpt_probs = cal_first_chatgpt_probs
    original_cal_second_chatgpt_probs = cal_second_chatgpt_probs
    original_test_chatgpt_probs = test_chatgpt_probs

    # Store results for all top-k values
    all_top_k_results = {}
    
    # Define delta globally for use in objective_pac
    delta = 0.1
    kernel = 5

    # Run experiments for each top-k value
    for top_k in top_k_values:
        print(f"\n{'='*60}")
        print(f"RUNNING EXPERIMENTS WITH TOP-K={top_k} PASSAGES")
        print(f"{'='*60}\n")

        # Apply top-k filtering to retrieved data
        cal_first_retrieved_scores, cal_first_chatgpt_semantic_ids, cal_first_chatgpt_probs = \
            limit_top_k_passages(original_cal_first_retrieved_scores, original_cal_first_chatgpt_semantic_ids, original_cal_first_chatgpt_probs, top_k)
        
        cal_second_retrieved_scores, cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs = \
            limit_top_k_passages(original_cal_second_retrieved_scores, original_cal_second_chatgpt_semantic_ids, original_cal_second_chatgpt_probs, top_k)
        
        test_retrieved_scores, test_chatgpt_semantic_ids, test_chatgpt_probs = \
            limit_top_k_passages(original_test_retrieved_scores, original_test_chatgpt_semantic_ids, original_test_chatgpt_probs, top_k)

        # Create a results dict for this top-k value
        topk_results = {"top_k": top_k}

        print("Individual components")
        retrieved_thr = utils.compute_threshold(cal_first_retrieved_scores, alpha=args.alpha/2)
        cal_first_scores = []
        for scores in cal_first_chatgpt_true_scores:
            cal_first_scores.append(np.max(scores))
        chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=args.alpha/2)

        retrieved_coverage = np.mean(np.array(cal_second_retrieved_true_scores) >= retrieved_thr)
        cal_second_scores = []
        for scores in cal_second_chatgpt_true_scores:
            cal_second_scores.append(np.max(scores))
        qa_coverage = np.mean(np.array(cal_second_scores) >= chatgpt_qa_thr)
        print('retrieval coverage', retrieved_coverage)
        print('qa coverage', qa_coverage)
        print('retrieve thr', retrieved_thr)
        print('qa thr', chatgpt_qa_thr)

        retrieved_coverage = np.mean(np.array(test_retrieved_true_scores) >= retrieved_thr)
        test_scores = []
        for scores in test_chatgpt_true_scores:
            test_scores.append(np.max(scores))
        qa_coverage = np.mean(np.array(test_scores) >= chatgpt_qa_thr)
        print('test retrieval coverage', retrieved_coverage)
        print('test qa coverage', qa_coverage)

        topk_results["retrieval_coverage"] = retrieved_coverage
        topk_results["qa_coverage"] = qa_coverage

        coverages = coverage(
            test_retrieved_true_scores, 
            test_chatgpt_true_scores,
            retrieved_thr,
            chatgpt_qa_thr
            )
        print('End-to-end coverage', np.mean(coverages))
        topk_results["end_to_end_coverage"] = np.mean(coverages)

        print("Individual compponents with PAC")
        retrieve_alpha = find_maximum_train_error_allow(args.alpha/2.0, delta/2.0, len(cal_first_indices))
        qa_alpha = find_maximum_train_error_allow(args.alpha/2.0, delta/2.0, len(cal_first_indices))
        
        # Fallback if function returns None
        if retrieve_alpha is None:
            retrieve_alpha = args.alpha/2.0
        if qa_alpha is None:
            qa_alpha = args.alpha/2.0
        
        retrieved_thr = utils.compute_threshold(cal_first_retrieved_scores, alpha=retrieve_alpha)
        cal_first_scores = []
        for scores in cal_first_chatgpt_true_scores:
            cal_first_scores.append(np.max(scores))
        chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=qa_alpha)

        retrieved_coverage = np.mean(np.array(cal_second_retrieved_true_scores) >= retrieved_thr)
        cal_second_scores = []
        for scores in cal_second_chatgpt_true_scores:
            cal_second_scores.append(np.max(scores))
        qa_coverage = np.mean(np.array(cal_second_scores) >= chatgpt_qa_thr)
        print('retrieval coverage', retrieved_coverage)
        print('qa coverage', qa_coverage)

        retrieved_coverage = np.mean(np.array(test_retrieved_true_scores) >= retrieved_thr)
        test_scores = []
        for scores in test_chatgpt_true_scores:
            test_scores.append(np.max(scores))
        qa_coverage = np.mean(np.array(test_scores) >= chatgpt_qa_thr)
        print('test retrieval coverage', retrieved_coverage)
        print('test qa coverage', qa_coverage)

        coverages = coverage(
            test_retrieved_true_scores, 
            test_chatgpt_true_scores,
            retrieved_thr,
            chatgpt_qa_thr
            )
        print('End-to-end coverage', np.mean(coverages))

        topk_results["retrieval_coverage_pac"] = retrieved_coverage
        topk_results["qa_coverage_pac"] = qa_coverage
        topk_results["end_to_end_coverage_pac"] = np.mean(coverages)

        # Diagnostic only: keep authors' objective unchanged, just observe entropy variation.
        entropy_diagnostic_rows = run_fixed_entropy_diagnostic()
        topk_results["entropy_diagnostic_fixed_configs"] = entropy_diagnostic_rows

        """
        Weight Bonf module
        """
        result = gp_minimize(
            func=objective,
            dimensions=dimensions,
            acq_func="EI",      # the acquisition function
            n_calls=15,
            random_state=args.seed,
            verbose=False,
            x0=[[1, 1]])

        print("Best fitness:", result.fun)
        print("Best parameters:", softmax(result.x))

        weights = softmax(result.x)
        alpha_retrieve = alpha * weights[0]
        alpha_qa = alpha * weights[1]
        retrieved_thr = utils.compute_threshold(cal_first_retrieved_scores, alpha=alpha_retrieve)
        cal_first_scores = []
        for scores in cal_first_chatgpt_true_scores:
            cal_first_scores.append(np.max(scores))
        chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
        results = evaluate(
            test_retrieved_scores, test_queries,
            test_answers, test_chatgpt_answers, 
            test_chatgpt_semantic_ids, test_chatgpt_probs,
            retrieved_thr, chatgpt_qa_thr, scorer=scorer, embedding_model=embedding_model,
            cluster=True)

        print('TRAC')
        print('Desired coverage rate', 1-args.alpha)
        print('Coverage', np.mean(results[0]))
        # print('Average answer', np.mean(results[1]))
        print('Average semantic', np.mean(results[2]))
        print('Average entropy', np.mean(results[3]))

        topk_results["TRAC_coverage"] = np.mean(results[0])
        topk_results["TRAC_average_semantic"] = np.mean(results[2])
        topk_results["TRAC_average_entropy"] = np.mean(results[3])

        alpha_retrieve = alpha * (1/2.0)
        alpha_qa = alpha * (1/2.0)
        retrieved_thr = utils.compute_threshold(cal_first_retrieved_scores, alpha=alpha_retrieve)
        cal_first_scores = []
        for scores in cal_first_chatgpt_true_scores:
            cal_first_scores.append(np.max(scores))
        chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
        results = evaluate(
            test_retrieved_scores, test_queries,
            test_answers, test_chatgpt_answers, 
            test_chatgpt_semantic_ids, test_chatgpt_probs,
            retrieved_thr, chatgpt_qa_thr, scorer=scorer, embedding_model=embedding_model,
            cluster=True, kernel=kernel)
        print('Bonf')
        print('Desired coverage rate', 1-args.alpha)
        print('Coverage', np.mean(results[0]))
        print('Average semantic', np.mean(results[2]))
        print('Average entropy', np.mean(results[3]))

        topk_results["Bonf_coverage"] = np.mean(results[0])
        topk_results["Bonf_average_semantic"] = np.mean(results[2])
        topk_results["Bonf_average_entropy"] = np.mean(results[3])

        alpha_retrieve = alpha * (1/2.0)
        alpha_qa = alpha * (1/2.0)

        alpha_retrieve_pac = find_maximum_train_error_allow(alpha_retrieve, delta/2.0, len(cal_first_indices))
        alpha_qa_pac = find_maximum_train_error_allow(alpha_qa, delta/2.0, len(cal_first_indices))
        
        # Fallback if function returns None
        if alpha_retrieve_pac is None:
            alpha_retrieve_pac = alpha_retrieve
        if alpha_qa_pac is None:
            alpha_qa_pac = alpha_qa

        retrieved_thr = utils.compute_threshold(cal_first_retrieved_scores, alpha=alpha_retrieve_pac)
        cal_first_scores = []
        for scores in cal_first_chatgpt_true_scores:
            cal_first_scores.append(np.max(scores))
        chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa_pac)
        results = evaluate(
            test_retrieved_scores, test_queries,
            test_answers, test_chatgpt_answers, 
            test_chatgpt_semantic_ids, test_chatgpt_probs,
            retrieved_thr, chatgpt_qa_thr, scorer=scorer, embedding_model=embedding_model,
            cluster=True, kernel=kernel)
        print('PAC-Bonf')
        print('Desired coverage rate', 1-args.alpha)
        print('Coverage', np.mean(results[0]))
        # print('Average answer', np.mean(results[1]))
        print('Average semantic', np.mean(results[2]))
        print('Average entropy', np.mean(results[3]))

        topk_results["PAC_Bonf_coverage"] = np.mean(results[0])
        # topk_results["PAC_Bonf_average_answer"] = np.mean(results[1])   
        topk_results["PAC_Bonf_average_semantic"] = np.mean(results[2])
        topk_results["PAC_Bonf_average_entropy"] = np.mean(results[3])

        """
        Weight PAC-TRAC module
        """
        result = gp_minimize(
            func=objective_pac,
            dimensions=dimensions,
            acq_func="EI",      # the acquisition function
            n_calls=15,
            random_state=args.seed,
            verbose=False,
            x0=[[1, 1]])

        print("Best fitness:", result.fun)
        print("Best parameters:", softmax(result.x))

        weights = softmax(result.x)
        alpha_retrieve = alpha * weights[0]
        alpha_qa = alpha * weights[1]
        alpha_retrieve_pac = find_maximum_train_error_allow(alpha_retrieve, delta/2.0, len(cal_first_indices))
        alpha_qa_pac = find_maximum_train_error_allow(alpha_qa, delta/2.0, len(cal_first_indices))
        
        # Fallback if function returns None
        if alpha_retrieve_pac is None:
            alpha_retrieve_pac = alpha_retrieve
        if alpha_qa_pac is None:
            alpha_qa_pac = alpha_qa
        
        retrieved_thr = utils.compute_threshold(cal_first_retrieved_scores, alpha=alpha_retrieve_pac)
        cal_first_scores = []
        for scores in cal_first_chatgpt_true_scores:
            cal_first_scores.append(np.max(scores))
        chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa_pac)
        results = evaluate(
            test_retrieved_scores, test_queries,
            test_answers, test_chatgpt_answers, 
            test_chatgpt_semantic_ids, test_chatgpt_probs,
            retrieved_thr, chatgpt_qa_thr, scorer=scorer, embedding_model=embedding_model,
            cluster=True, kernel=kernel)

        print('PAC-TRAC')
        print('Desired coverage rate', 1-args.alpha)
        print('Coverage', np.mean(results[0]))
        # print('Average answer', np.mean(results[1]))
        print('Average semantic', np.mean(results[2]))
        print('Average entropy', np.mean(results[3]))

        topk_results["PAC_TRAC_coverage"] = np.mean(results[0])
        topk_results["PAC_TRAC_average_semantic"] = np.mean(results[2])
        topk_results["PAC_TRAC_average_entropy"] = np.mean(results[3])

        results = evaluate_vanila(
            test_retrieved_scores, test_queries,
            test_answers, test_chatgpt_answers, 
            test_chatgpt_semantic_ids, test_chatgpt_probs,
            scorer=scorer, embedding_model=embedding_model,
            cluster=True, kernel=20)

        print('Vanila')
        print('Desired coverage rate', 1-args.alpha)
        print('Coverage', np.mean(results[0]))
        print('Average answer', np.mean(results[1]))
        print('Average semantic', np.mean(results[2]))
        print('Average entropy', np.mean(results[3]))

        topk_results["Vanila_coverage"] = np.mean(results[0])
        # topk_results["PAC_Bonf_average_answer"] = np.mean(results[1])   
        topk_results["Vanila_average_semantic"] = np.mean(results[2])
        topk_results["Vanila_average_entropy"] = np.mean(results[3])

        # Store results for this top-k value
        all_top_k_results[f"top_k_{top_k}"] = topk_results

    # Print comparison summary
    print(f"\n{'='*60}")
    print("TOP-K COMPARISON SUMMARY")
    print(f"{'='*60}")
    for top_k in top_k_values:
        key = f"top_k_{top_k}"
        if key in all_top_k_results:
            res = all_top_k_results[key]
            print(f"\nTop-K={top_k}:")
            print(f"  TRAC Coverage: {res.get('TRAC_coverage', 'N/A')}")
            print(f"  TRAC Average Semantic: {res.get('TRAC_average_semantic', 'N/A')}")
            print(f"  TRAC Average Entropy: {res.get('TRAC_average_entropy', 'N/A')}")
            print(f"  PAC-TRAC Coverage: {res.get('PAC_TRAC_coverage', 'N/A')}")
            print(f"  PAC-TRAC Average Semantic: {res.get('PAC_TRAC_average_semantic', 'N/A')}")
            print(f"  PAC-TRAC Average Entropy: {res.get('PAC_TRAC_average_entropy', 'N/A')}")
    print()
    print()
    
    # Add top-k results to main results dict
    results_dict["all_top_k_results"] = all_top_k_results
    
    with open("../collected_results/chatgpt_results_semantic_selection.txt", "a") as f:
        json.dump(results_dict, f)
        f.write('\n')