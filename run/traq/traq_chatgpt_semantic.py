import os
from xml.parsers.expat import model
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"]="4,5,6,7"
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
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances

from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from skopt.space import Real
from skopt import gp_minimize
from skopt.utils import use_named_args
import multiprocessing
from multiprocessing import Value
import run.traq.traq_chatgpt as traq_chatgpt
import pickle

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

def read_chatgpt_results(task, dir='collected_data'):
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

def run(i, shared_includes, shared_semantic_counts, retrieved_thr, chatgpt_qa_thr, test_queries_list,
        test_retrieved_scores_list, test_answers_list, \
        test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster=True, kernel=40, verbose=True):
    includes = []
    semantics_total = []
    coverages = []
    semantic_counts = []
    for idx, (query_tmp, retrieved_scores_tmp, answers_tmp,\
                chatgpt_semantic_ids_tmp, chatgpt_probs_tmp) \
        in tqdm(enumerate(zip(
            test_queries_list[i], test_retrieved_scores_list[i], test_answers_list[i], \
            test_chatgpt_semantic_ids_list[i], test_chatgpt_probs_list[i])), total=len(test_retrieved_scores_list[i])):

        include = False
        retrieved_count = 0
        semantics = []
        for retrieved_score, semantic_set_ids, probs in zip(retrieved_scores_tmp, chatgpt_semantic_ids_tmp, chatgpt_probs_tmp):
                if retrieved_score < retrieved_thr:
                    continue
                else:
                    retrieved_count += 1
                    for predicted_answer in semantic_set_ids.keys():
                        concept_id = semantic_set_ids[predicted_answer]
                        prob = probs[concept_id]
                        if prob >= chatgpt_qa_thr:
                            semantics.append(predicted_answer)

                            # TODO: check if the semantic is consistent with true answer
                            if include is False:
                                for answer_tmp in answers_tmp:
                                    scores = scorer.score(answer_tmp,
                                                            predicted_answer)
                                    scores = scores['rouge1'][2]
                                    if scores >= 0.3:  
                                        include = True
                                        break
        if cluster:
            unique_generated_texts, item_occurance = \
                utils.unique_items(semantics)
            semantic_counts.append(len(unique_generated_texts))
        else:
            semantic_counts.append(len(semantics))
        semantics_total.append(semantic_set_ids)
        includes.append(include)
    print("semantics" , semantics)
    shared_includes.value += np.sum(includes)
    shared_semantic_counts.value += np.sum(semantic_counts)

def evaluate(
        test_retrieved_scores,
        test_queries, test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        retrieved_thr, chatgpt_qa_thr, scorer, embedding_model=None,
        cluster=True, kernel=40, verbose=True):
    
    length = len(test_retrieved_scores)
    lens = np.linspace(0, length, kernel+1)
    test_queries_list = [test_queries[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_retrieved_scores_list = [test_retrieved_scores[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_semantic_ids_list = [test_chatgpt_semantic_ids[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_probs_list = [test_chatgpt_probs[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_answers_list = [test_answers[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    print("test_queries_list", len(test_queries_list))
    
    for i in range(kernel):
        print(f"test_queries_list[{i}]", len(test_queries_list[i]))
        
    processes = []
    shared_includes = Value('f', 0.0)
    shared_semantic_counts = Value('f', 0.0)

    for i in range(0, kernel):
        p = multiprocessing.Process(target=run, 
                       args=(
                            i, shared_includes, shared_semantic_counts, retrieved_thr, chatgpt_qa_thr, test_queries_list, test_retrieved_scores_list, test_answers_list, \
                            test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster, kernel, verbose))
        processes.append(p)
        p.start()

    for process in processes:
        process.join()
    return shared_includes.value/length, 0.0, shared_semantic_counts.value/length


def run_vanila(i, shared_includes, shared_semantic_counts, test_queries_list,
        test_retrieved_scores_list, test_answers_list, \
        test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster=True, kernel=40, verbose=True):
        includes = []
        semantics_total = []
        coverages = []
        semantic_counts = []
        for idx, (query_tmp, retrieved_scores_tmp, answers_tmp,\
                chatgpt_semantic_ids_tmp, chatgpt_probs_tmp) \
            in tqdm(enumerate(zip(
                test_queries_list[i], test_retrieved_scores_list[i], test_answers_list[i], \
                test_chatgpt_semantic_ids_list[i], test_chatgpt_probs_list[i])), total=len(test_retrieved_scores_list[i])):

            include = False
            retrieved_count = 0
            semantics = []
            for retrieved_score, semantic_set_ids, probs in zip(retrieved_scores_tmp, chatgpt_semantic_ids_tmp, chatgpt_probs_tmp):
                retrieved_count += 1
                for predicted_answer in semantic_set_ids.keys():
                    concept_id = semantic_set_ids[predicted_answer]
                    prob = probs[concept_id]
                    semantics.append(predicted_answer)
                    if include is False:
                        for answer_tmp in answers_tmp:
                            scores = scorer.score(answer_tmp,
                                                  predicted_answer)
                            scores = scores['rouge1'][2]
                            if scores >= 0.3:
                                include = True
                break
            if cluster:
                unique_generated_texts, item_occurance = \
                    utils.unique_items(semantics)
                semantic_counts.append(len(unique_generated_texts))
            else:
                semantic_counts.append(len(semantics))
            semantics_total.append(semantic_set_ids)
            includes.append(include)
        shared_includes.value += np.sum(includes)
        shared_semantic_counts.value += np.sum(semantic_counts)

def evaluate_vanila(
        test_retrieved_scores, 
        test_queries, test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        scorer, embedding_model=None,
        cluster=True, kernel=40, verbose=True):
    
    length = len(test_retrieved_scores)
    lens = np.linspace(0, length, kernel+1)
    test_queries_list = [test_queries[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_retrieved_scores_list = [test_retrieved_scores[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_semantic_ids_list = [test_chatgpt_semantic_ids[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_probs_list = [test_chatgpt_probs[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_answers_list = [test_answers[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    
    # processes = []
    # shared_includes = torch.zeros(1).cuda()
    # shared_includes.share_memory_()
    # shared_semantic_counts = torch.zeros(1).cuda()
    # shared_semantic_counts.share_memory_()

    processes = []
    shared_includes = Value('f', 0.0)
    shared_semantic_counts = Value('f', 0.0)

    for i in range(0, kernel):
        p = multiprocessing.Process(target=run_vanila, 
                       args=(
                            i, shared_includes, shared_semantic_counts, test_queries_list, test_retrieved_scores_list, test_answers_list, \
                            test_chatgpt_semantic_ids_list, test_chatgpt_probs_list, scorer, embedding_model, cluster, kernel, verbose))
        processes.append(p)
        p.start()

    for process in processes:
        process.join()

    return shared_includes.value/length, 0.0, shared_semantic_counts.value/length



w1 = Real(name='w1', low=0.0, high=1.0)
w2 = Real(name='w2', low=0.0, high=1.0)

def softmax(vec):
    nom = np.exp(vec - np.mean(vec))
    return nom / np.sum(nom)

# Gather the search-space dimensions in a list.
dimensions = [w1, w2]

"""
Weight BONF module
"""
w1 = Real(name='w1', low=0.0, high=1.0)
w2 = Real(name='w2', low=0.0, high=1.0)

# Gather the search-space dimensions in a list.
dimensions = [w1, w2]


@use_named_args(dimensions=dimensions)
def objective(w1, w2):
    weights = softmax(np.array([w1, w2])).reshape(-1, 1)
    alpha_retrieve = alpha * weights[0]
    alpha_qa = alpha * weights[1]
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
    results = evaluate(
    cal_second_retrieved_scores, cal_second_queries,
    cal_second_answers, cal_second_chatgpt_answers,
    cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs,
    retrieved_thr, chatgpt_qa_thr,
    scorer=scorer,
    embedding_model = semantic_model
,
    cluster=True
)
    coverage = np.mean(results[0])
    average_answer = np.mean(results[1])
    average_semantic = np.mean(results[2])
    return average_semantic


@use_named_args(dimensions=dimensions)
def objective_pac(w1, w2):
    weights = softmax(np.array([w1, w2])).reshape(-1, 1)
    alpha_retrieve = alpha * weights[0]
    alpha_qa = alpha * weights[1]
    alpha_retrieve_pac = find_maximum_train_error_allow(alpha_retrieve, delta/2.0, len(cal_first_indices))
    alpha_qa_pac = find_maximum_train_error_allow(alpha_qa, delta/2.0, len(cal_first_indices))

    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve_pac)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa_pac)
    print("alpha_qa_pac:", alpha_qa_pac)
    results = evaluate(
    cal_second_retrieved_scores, cal_second_queries,
    cal_second_answers, cal_second_chatgpt_answers,
    cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs,
    retrieved_thr, chatgpt_qa_thr,
    scorer=scorer,
    embedding_model = semantic_model
,
    cluster=True
)
    coverage = np.mean(results[0])
    average_answer = np.mean(results[1])
    average_semantic = np.mean(results[2])
    return average_semantic

def compute_semantic_clusterring(model, tokenizer,
                                 question, answers):
    # filter out non-unique answers
    unique_generated_texts, item_occurance = \
        utils.unique_items(answers)

     #unique_generated_texts = list(set(answers))
    semantic_set_ids = {}
    for index, answer in enumerate(unique_generated_texts):
        semantic_set_ids[answer] = index
    print('Number of unique answers:', len(unique_generated_texts))

    with torch.no_grad():
        semantics = [0]
        for i in range(1, len(unique_generated_texts)):
            included = False
            for semantic in semantics:
                qa_1 = question + ' ' + unique_generated_texts[semantic]
                qa_2 = question + ' ' + unique_generated_texts[i]

                input = qa_1 + ' [SEP] ' + qa_2
                encoded_input = tokenizer.encode(input, padding=True)
                prediction = model(torch.tensor([encoded_input], device='cuda'))['logits']
                predicted_label = torch.argmax(prediction, dim=1)

                reverse_input = qa_2 + ' [SEP] ' + qa_1
                encoded_reverse_input = tokenizer.encode(
                    reverse_input,
                    padding=True)
                reverse_prediction = model(torch.tensor([encoded_reverse_input], device='cuda'))['logits']
                reverse_predicted_label = torch.argmax(
                    reverse_prediction,
                    dim=1)

                if 2 in predicted_label and 2 in reverse_predicted_label:
                    semantic_set_ids[unique_generated_texts[i]] = \
                        semantic_set_ids[unique_generated_texts[semantic]]
                    included = True
                    break
            if not included:
                semantics.append(i)

    semantic_probs = utils.get_semantic_prob(semantic_set_ids, item_occurance)
    return semantic_set_ids, semantic_probs, item_occurance

################# Matrice de similarité NLI  #####################

def compute_nli_similarity_matrix(question, answers, tokenizer, model):
    """
    Build a symmetric NLI similarity matrix for a set of answers.

    For each pair (a_i, a_j), we compute the entailment probability in both
    directions and keep the minimum to obtain a symmetric relation.

    The return matrix S satisfies:
        S[i, j] = min(P(entailment | a_i, a_j), P(entailment | a_j, a_i))
    and S[i, i] = 1.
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
            forward = probs[0, 2].item()  # entailment class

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


def pairwise_mse_loss(S_nli, S_emb):
    """Compute a simple mean squared error between two similarity matrices."""
    S_nli = np.asarray(S_nli, dtype=np.float64)
    S_emb = np.asarray(S_emb, dtype=np.float64)
    return float(np.mean((S_nli - S_emb) ** 2))


def rowwise_kl_divergence(S_nli, S_emb, eps=1e-12):
    """Compute a row-wise KL divergence between normalized similarity matrices."""
    S_nli = np.asarray(S_nli, dtype=np.float64)
    S_emb = np.asarray(S_emb, dtype=np.float64)

    p = S_nli / (S_nli.sum(axis=1, keepdims=True) + eps)
    q = S_emb / (S_emb.sum(axis=1, keepdims=True) + eps)

    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)

    return float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=1)))


def compare_semantic_spaces(question, answers, nli_tokenizer=None, nli_model=None,
                           embedding_model=None, return_matrices=True):
    """
    Compare the semantic structure induced by NLI versus by embeddings.

    Parameters
    ----------
    question : str
        The query text used for the NLI pair construction.
    answers : list[str]
        Candidate answers to compare.
    nli_tokenizer, nli_model : optional
        NLI tokenizer and model used to produce S_nli.
    embedding_model : optional
        SentenceTransformer or similar embedding encoder used to produce S_emb.
    return_matrices : bool
        Whether to include the full matrices in the returned dict.

    Returns
    -------
    dict
        Contains the unique answers, the NLI matrix, the embedding matrix,
        and the divergence losses when both spaces are available.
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

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='squad1', help='nq, trivia, squad1, bio, nq_fewshot')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--semantic', type=bool, default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fewshot', action='store_true')
    parser.add_argument("--collect", action="store_true")
    parser.add_argument('--subset-size', type=int, default=None)
    args = parser.parse_args()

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
    semantic = args.semantic
    semantic_tokenizer = None
    semantic_model = None


    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                            use_stemmer=True)
    if semantic:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    
        device = "cuda" if torch.cuda.is_available() else "cpu"

        semantic_tokenizer = AutoTokenizer.from_pretrained(
        "microsoft/deberta-large-mnli",
        local_files_only=True
    )

        semantic_model = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/deberta-large-mnli",
        local_files_only=True
    ).to(device)


    if args.fewshot:
        feasibilities, retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc = \
            read_chatgpt_results("nq_fewshot")
    else:

        feasibilities, retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc = \
        read_chatgpt_results(task)
         # ✅ APPLY SUBSET HERE
        if args.subset_size is not None:
            retrieved_scores = retrieved_scores[:args.subset_size]
            retrieved_true_scores = retrieved_true_scores[:args.subset_size]
            queries = queries[:args.subset_size]
            answers = answers[:args.subset_size]
            chatgpt_true_scores = chatgpt_true_scores[:args.subset_size]
            chatgpt_answers = chatgpt_answers[:args.subset_size]
            chatgpt_passages = chatgpt_passages[:args.subset_size]
            chatgpt_semantics = chatgpt_semantics[:args.subset_size]
            chatgpt_occurances = chatgpt_occurances[:args.subset_size]
            chatgpt_semantic_ids = chatgpt_semantic_ids[:args.subset_size]
            chatgpt_probs = chatgpt_probs[:args.subset_size]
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
                    generated_answer,
                )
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

    chatgpt_true_scores = traq_chatgpt.read_list(os.path.join("collected_data", f'chatgpt_true_scores_{task}_semantic.p'))
    chatgpt_answers_occurances = traq_chatgpt.read_list(os.path.join("collected_data", f'chatgpt_occurances_{task}_semantic.p'))
    chatgpt_semantic_ids = traq_chatgpt.read_list(os.path.join("collected_data", f'chatgpt_semantic_ids_{task}_semantic.p'))
    chatgpt_probs = traq_chatgpt.read_list(os.path.join("collected_data", f'chatgpt_probs_{task}_semantic.p'))
    answers = traq_chatgpt.read_list(os.path.join("collected_data", f'chatgpt_true_answers_{task}_semantic.p'))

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

    print("Individual components")
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=args.alpha/2)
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
    results_dict["retrieval_coverage"] = retrieved_coverage
    results_dict["qa_coverage"] = qa_coverage

    coverages = coverage(
        test_retrieved_true_scores, 
        test_chatgpt_true_scores,
        retrieved_thr,
        chatgpt_qa_thr
        )
    print('End-to-end coverage', np.mean(coverages))
    results_dict["end_to_end_coverage"] = np.mean(coverages)

    print("Individual compponents with PAC")
    delta = 0.1
    retrieve_alpha = find_maximum_train_error_allow(args.alpha/2.0, delta/2.0, len(cal_first_indices))
    qa_alpha = find_maximum_train_error_allow(args.alpha/2.0, delta/2.0, len(cal_first_indices))
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=retrieve_alpha)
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

    results_dict["retrieval_coverage_pac"] = retrieved_coverage
    results_dict["qa_coverage_pac"] = qa_coverage
    results_dict["end_to_end_coverage_pac"] = np.mean(coverages)

    kernel = 5

    """
    Weight TRAC module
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

    weights = softmax(result.x).reshape(-1, 1)
    alpha_retrieve = alpha * weights[0]
    alpha_qa = alpha * weights[1]
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
    results = evaluate(
    cal_second_retrieved_scores, cal_second_queries,
    cal_second_answers, cal_second_chatgpt_answers,
    cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs,
    retrieved_thr, chatgpt_qa_thr,
    scorer=scorer,
    embedding_model = semantic_model
,
    cluster=True
)

    print('TRAC')
    print('Desired coverage rate', 1-args.alpha)
    print('Coverage', np.mean(results[0]))
    # print('Average answer', np.mean(results[1]))
    print('Average semantic', np.mean(results[2]))

    results_dict["TRAC_coverage"] = np.mean(results[0])
    results_dict["TRAC_average_semantic"] = np.mean(results[2])
###############################
    alpha_retrieve = alpha * (1/2.0)
    alpha_qa = alpha * (1/2.0)
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
    results = evaluate(
    cal_second_retrieved_scores, cal_second_queries,
    cal_second_answers, cal_second_chatgpt_answers,
    cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs,
    retrieved_thr, chatgpt_qa_thr,
    scorer=scorer,
    embedding_model = semantic_model
,
    cluster=True
)
    print('Bonf')
    print('Desired coverage rate', 1-args.alpha)
    print('Coverage', np.mean(results[0]))
    print('Average semantic', np.mean(results[2]))

    results_dict["Bonf_coverage"] = np.mean(results[0])
    results_dict["Bonf_average_semantic"] = np.mean(results[2])

    alpha_retrieve = alpha * (1/2.0)
    alpha_qa = alpha * (1/2.0)

    delta = 0.1
    alpha_retrieve_pac = find_maximum_train_error_allow(alpha_retrieve, delta/2.0, len(cal_first_indices))
    alpha_qa_pac = find_maximum_train_error_allow(alpha_qa, delta/2.0, len(cal_first_indices))

    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve_pac)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa_pac)
    results = evaluate(
    cal_second_retrieved_scores, cal_second_queries,
    cal_second_answers, cal_second_chatgpt_answers,
    cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs,
    retrieved_thr, chatgpt_qa_thr,
    scorer=scorer,
    embedding_model = semantic_model
,
    cluster=True
)
    print('PAC-Bonf')
    print('Desired coverage rate', 1-args.alpha)
    print('Coverage', np.mean(results[0]))
    # print('Average answer', np.mean(results[1]))
    print('Average semantic', np.mean(results[2]))

    results_dict["PAC_Bonf_coverage"] = np.mean(results[0])
    # results_dict["PAC_Bonf_average_answer"] = np.mean(results[1])   
    results_dict["PAC_Bonf_average_semantic"] = np.mean(results[2])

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

    weights = softmax(result.x).reshape(-1, 1)
    alpha_retrieve = alpha * weights[0]
    alpha_qa = alpha * weights[1]
    alpha_retrieve_pac = find_maximum_train_error_allow(alpha_retrieve, delta/2.0, len(cal_first_indices))
    alpha_qa_pac = find_maximum_train_error_allow(alpha_qa, delta/2.0, len(cal_first_indices))
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve_pac)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa_pac)
    results = evaluate(
    cal_second_retrieved_scores, cal_second_queries,
    cal_second_answers, cal_second_chatgpt_answers,
    cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs,
    retrieved_thr, chatgpt_qa_thr,
    scorer=scorer,
    embedding_model = semantic_model
,
    cluster=True
)

    print('PAC-TRAC')
    print('Desired coverage rate', 1-args.alpha)
    print('Coverage', np.mean(results[0]))
    # print('Average answer', np.mean(results[1]))
    print('Average semantic', np.mean(results[2]))

    results_dict["PAC_TRAC_coverage"] = np.mean(results[0])
    results_dict["PAC_TRAC_average_semantic"] = np.mean(results[2])

    results = evaluate_vanila(
        retrieved_scores, queries,
        answers, chatgpt_answers, 
        chatgpt_semantic_ids, chatgpt_probs,
        scorer=scorer, embedding_model = semantic_model
,
        cluster=True, kernel=20)

    print('Vanila')
    print('Desired coverage rate', 1-args.alpha)
    print('Coverage', np.mean(results[0]))
    print('Average answer', np.mean(results[1]))
    print('Average semantic', np.mean(results[2]))

    results_dict["Vanila_coverage"] = np.mean(results[0])
    # results_dict["PAC_Bonf_average_answer"] = np.mean(results[1])   
    results_dict["Vanila_average_semantic"] = np.mean(results[2])
    print()
    print()
    
    with open("../collected_results/chatgpt_results_semantic_selection.txt", "a") as f:
        json.dump(results_dict, f)
        f.write('\n')