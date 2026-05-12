import os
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
import pickle
import json
from misc import tasks
from tqdm import tqdm
from skopt.space import Real
from skopt import gp_minimize
from skopt.utils import use_named_args
import multiprocessing
from multiprocessing import Value

def write_list(a_list, file_name):
    """
    Sauvegarde une liste dans un fichier binaire en utilisant pickle.

    Entrées:
    - a_list (list): La liste à sauvegarder.
    - file_name (str): Le chemin du fichier où la liste sera sauvegardée.

    Sorties:
    - None: La fonction affiche un message de confirmation à la fin.
    """
    # store list in binary file so 'wb' mode
    with open(file_name, 'wb') as fp:
        pickle.dump(a_list, fp)
        print('Done writing list into a binary file')
def read_list(file_name):
    """
    Charge une liste depuis un fichier binaire en utilisant pickle.

    Entrées:
    - file_name (str): Le chemin du fichier binaire contenant la liste.

    Sorties:
    - list: La liste chargée depuis le fichier.
    """
    # for reading also binary mode is important
    with open(file_name, 'rb') as fp:
        n_list = pickle.load(fp)
        return n_list
    
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"],
                                        use_stemmer=True)

def read_chatgpt_results(task, dir=None):
    """
    Charge divers résultats liés à ChatGPT depuis des fichiers sérialisés pour une tâche donnée.

    Entrées:
    - task (str): Le nom de la tâche (par ex., 'nq', 'squad1', 'trivia', 'bio').
    - dir (str): Le chemin du répertoire où se trouvent les fichiers. Par défaut '../../collected_data'.

    Sorties:
    - tuple: Un tuple contenant les données chargées suivantes:
        - retrieved_scores: Liste des scores de récupération.
        - retrieved_true_scores: Liste des scores vrais de récupération.
        - queries: Liste des requêtes.
        - answers: Liste des réponses.
        - chatgpt_true_scores: Liste des scores vrais de ChatGPT.
        - chatgpt_answers: Liste des réponses de ChatGPT.
        - chatgpt_passages: Liste des passages de ChatGPT.
        - chatgpt_semantics: Liste des sémantiques de ChatGPT.
        - chatgpt_occurances: Liste des occurrences de ChatGPT.
        - chatgpt_semantic_ids: Liste des identifiants sémantiques de ChatGPT.
        - chatgpt_probs: Liste des probabilités de ChatGPT.
        - retrieved_scores_unc: Liste des scores de récupération incertains.
        - retrieved_true_scores_unc: Liste des scores vrais de récupération incertains.
        - queries_unc: Liste des requêtes incertaines.
        - answers_unc: Liste des réponses incertaines.
        - passages_unc: Liste des passages incertains.
        - chatgpt_true_scores_unc: Liste des scores vrais de ChatGPT incertains.
        - chatgpt_answers_unc: Liste des réponses de ChatGPT incertaines.
        - chatgpt_occurances_unc: Liste des occurrences de ChatGPT incertaines.
        - chatgpt_semantic_ids_unc: Liste des identifiants sémantiques de ChatGPT incertains.
        - chatgpt_probs_unc: Liste des probabilités de ChatGPT incertaines.
    """
    if dir is None:
        dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'collected_data'))    
        """
        Niveau 3 (où est le script)     : TRAQ\run\traq\ ← traq_chatgpt.py
        Niveau 2 (après 1er ..)         : TRAQ\run\
        Niveau 1 (après 2e ..)          : TRAQ\ ← collected_data est ici (même niveau que run)
        Destination finale              : TRAQ\collected_data\
            
        """

    retrieved_scores = read_list(os.path.join(dir, f'chatgpt_retrieved_scores_{task}.p'))
    retrieved_true_scores = read_list(os.path.join(dir, f'chatgpt_retrieved_true_scores_{task}.p'))
    queries = read_list(os.path.join(dir, f'chatgpt_queries_{task}.p'))
    answers = read_list(os.path.join(dir, f'chatgpt_answers_{task}.p'))
    chatgpt_true_scores = read_list(os.path.join(dir, f'chatgpt_true_scores_{task}.p'))
    chatgpt_answers = read_list(os.path.join(dir, f'chatgpt_answers_{task}.p'))
    chatgpt_passages = read_list(os.path.join(dir, f'chatgpt_passages_{task}.p'))
    chatgpt_semantics = read_list(os.path.join(dir, f'chatgpt_semantics_{task}.p'))
    chatgpt_occurances = read_list(os.path.join(dir, f'chatgpt_occurances_{task}.p'))
    chatgpt_semantic_ids = read_list(os.path.join(dir, f'chatgpt_semantic_ids_{task}.p'))
    chatgpt_probs = read_list(os.path.join(dir, f'chatgpt_probs_{task}.p'))
    retrieved_scores_unc = read_list(os.path.join(dir, f'chatgpt_retrieved_scores_unc_{task}.p'))
    retrieved_true_scores_unc = read_list(os.path.join(dir, f'chatgpt_retrieved_true_scores_unc_{task}.p'))
    queries_unc = read_list(os.path.join(dir, f'chatgpt_queries_unc_{task}.p'))
    answers_unc = read_list(os.path.join(dir, f'chatgpt_answers_unc_{task}.p'))
    passages_unc = read_list(os.path.join(dir, f'chatgpt_passages_unc_{task}.p'))
    chatgpt_true_scores_unc = read_list(os.path.join(dir, f'chatgpt_true_scores_unc_{task}.p'))
    chatgpt_answers_unc = read_list(os.path.join(dir, f'chatgpt_answers_unc_{task}.p'))
    chatgpt_occurances_unc = read_list(os.path.join(dir, f'chatgpt_occurances_unc_{task}.p'))
    chatgpt_semantic_ids_unc = read_list(os.path.join(dir, f'chatgpt_semantic_ids_unc_{task}.p'))
    chatgpt_probs_unc = read_list(os.path.join(dir, f'chatgpt_probs_unc_{task}.p'))
    return retrieved_scores, retrieved_true_scores, queries, answers, \
        chatgpt_true_scores, chatgpt_answers, chatgpt_passages, \
        chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, \
        chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, \
        queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, \
        chatgpt_answers_unc, chatgpt_occurances_unc, \
        chatgpt_semantic_ids_unc, chatgpt_probs_unc

def coverage(
        retrieved_true_scores_list, opensource_true_scores_list,
        retrieved_thr, qa_thr):
    """
    Calcule la couverture basée sur les scores vrais de récupération et de QA par rapport aux seuils.

    Entrées:
    - retrieved_true_scores_list (list): Liste des scores vrais pour les éléments récupérés.
    - opensource_true_scores_list (list): Liste des scores vrais pour QA (probablement ChatGPT).
    - retrieved_thr (float): Seuil pour les scores de récupération.
    - qa_thr (float): Seuil pour les scores de QA.

    Sorties:
    - list: Une liste de valeurs booléennes indiquant si chaque élément dépasse les deux seuils.
    """
    includes = []
    for idx, (retrieved_true_score, opensource_true_score) in enumerate(zip(retrieved_true_scores_list, opensource_true_scores_list)):
#         if idx > 20:
        opensource_true_score = np.max(opensource_true_score)
        include = True if (retrieved_true_score >= retrieved_thr and 
                        opensource_true_score >= qa_thr) \
                    else False
        includes.append(include)
    return includes


def _evaluate_worker(i, test_retrieved_scores_list, test_answers_list,
                     test_chatgpt_semantic_ids_list, test_chatgpt_probs_list,
                     retrieved_thr, chatgpt_qa_thr, scorer, cluster,
                     shared_includes, shared_semantic_counts, vanilla=False):
    """
    Fonction worker pour l'évaluation multiprocessing des données de test.

    Entrées:
    - i (int): Index du worker/processus.
    - test_retrieved_scores_list (list): Liste des scores de récupération pour les chunks de données de test.
    - test_answers_list (list): Liste des réponses pour les chunks de données de test.
    - test_chatgpt_semantic_ids_list (list): Liste des identifiants sémantiques de ChatGPT pour les chunks de données de test.
    - test_chatgpt_probs_list (list): Liste des probabilités de ChatGPT pour les chunks de données de test.
    - retrieved_thr (float): Seuil pour les scores de récupération.
    - chatgpt_qa_thr (float): Seuil pour les scores de QA de ChatGPT.
    - scorer (RougeScorer): Objet scorer pour l'évaluation des réponses.
    - cluster (bool): Si True, effectue le clustering sur les sémantiques.
    - shared_includes (Value): Valeur partagée pour accumuler le comptage des inclusions.
    - shared_semantic_counts (Value): Valeur partagée pour accumuler le comptage des sémantiques.
    - vanilla (bool, optionnel): Si True, utilise l'évaluation vanilla sans seuils. Par défaut False.

    Sorties:
    - None: Met à jour les valeurs partagées avec les inclusions et comptages sémantiques calculés.
    """
    includes = []
    semantics_total = []
    semantic_counts = []
    for idx, (retrieved_scores_tmp, answers_tmp, \
            chatgpt_semantic_ids_tmp, chatgpt_probs_tmp) \
        in tqdm(enumerate(zip(
            test_retrieved_scores_list[i], test_answers_list[i], \
            test_chatgpt_semantic_ids_list[i], test_chatgpt_probs_list[i])), total=len(test_retrieved_scores_list[i])):

        include = False
        retrieved_count = 0
        semantics = []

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

                        if include is False:
                            for answer_tmp in answers_tmp:
                                scores = scorer.score(answer_tmp,
                                                      predicted_answer)
                                scores = scores['rouge1'][2]
                                if scores >= 0.3:
                                    include = True
                                    break
            if vanilla:
                break
        if cluster:
            semantic_set_ids, semantic_probs, item_occurance = \
                        utils.clustering(semantics, "", scorer=scorer)
            semantic_counts.append(len(semantic_probs.keys()))
        else:
            semantic_counts.append(len(semantics))
        semantics_total.append(semantic_set_ids)
#         answer_counts.append(retrieved_count)
        includes.append(include)
    shared_includes.value += np.sum(includes)
    shared_semantic_counts.value += np.sum(semantic_counts)


def evaluate(
        test_retrieved_scores,
        test_queries, test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        retrieved_thr, chatgpt_qa_thr, scorer,
        cluster=True, kernel=40, verbose=True, sample=True):
    """
    Évalue les données de test en utilisant le multiprocessing pour calculer la couverture et les comptages sémantiques.

    Entrées:
    - test_retrieved_scores (list): Scores de récupération pour les données de test.
    - test_queries (list): Requêtes de test.
    - test_answers (list): Réponses de vérité terrain pour les données de test.
    - test_chatgpt_answers (list): Réponses de ChatGPT pour les données de test.
    - test_chatgpt_semantic_ids (list): Identifiants sémantiques de ChatGPT pour les données de test.
    - test_chatgpt_probs (list): Probabilités de ChatGPT pour les données de test.
    - retrieved_thr (float): Seuil pour les scores de récupération.
    - chatgpt_qa_thr (float): Seuil pour les scores de QA de ChatGPT.
    - scorer (RougeScorer): Scorer pour l'évaluation des réponses.
    - cluster (bool, optionnel): Si True, agrège les sémantiques. Par défaut True.
    - kernel (int, optionnel): Nombre de processus à utiliser. Par défaut 40.
    - verbose (bool, optionnel): Si True, affiche une sortie détaillée. Par défaut True.
    - sample (bool, optionnel): Si True, échantillonne les données. Par défaut True.

    Sorties:
    - tuple: (coverage_rate, average_answer_count, average_semantic_count)
        - coverage_rate (float): Proportion des éléments de test qui remplissent les critères.
        - average_answer_count (float): Toujours 0.0 dans cette implémentation.
        - average_semantic_count (float): Nombre moyen d'éléments sémantiques par élément de test.
    """
    length = len(test_retrieved_scores)
    lens = np.linspace(0, length, kernel+1)
    test_retrieved_scores_list = [test_retrieved_scores[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_semantic_ids_list = [test_chatgpt_semantic_ids[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_probs_list = [test_chatgpt_probs[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_answers_list = [test_answers[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    
    processes = []
    shared_includes = Value('f', 0.0)
    shared_semantic_counts = Value('f', 0.0)

    for i in range(0, kernel):
        p = multiprocessing.Process(
            target=_evaluate_worker,
            args=(i, test_retrieved_scores_list, test_answers_list,
                  test_chatgpt_semantic_ids_list, test_chatgpt_probs_list,
                  retrieved_thr, chatgpt_qa_thr, scorer, cluster,
                  shared_includes, shared_semantic_counts, False))
        processes.append(p)
        p.start()

    for process in processes:
        process.join()
        
    return shared_includes.value/length, 0.0, shared_semantic_counts.value/length

def evaluate_vanila(
        test_retrieved_scores,
        test_queries, test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs, scorer,
        cluster=True, kernel=40, verbose=True, sample=True):
    """
    Évalue les données de test en mode vanilla (sans seuils) en utilisant le multiprocessing.

    Entrées:
    - test_retrieved_scores (list): Scores de récupération pour les données de test.
    - test_queries (list): Requêtes de test.
    - test_answers (list): Réponses de vérité terrain pour les données de test.
    - test_chatgpt_answers (list): Réponses de ChatGPT pour les données de test.
    - test_chatgpt_semantic_ids (list): Identifiants sémantiques de ChatGPT pour les données de test.
    - test_chatgpt_probs (list): Probabilités de ChatGPT pour les données de test.
    - scorer (RougeScorer): Scorer pour l'évaluation des réponses.
    - cluster (bool, optionnel): Si True, agrège les sémantiques. Par défaut True.
    - kernel (int, optionnel): Nombre de processus à utiliser. Par défaut 40.
    - verbose (bool, optionnel): Si True, affiche une sortie détaillée. Par défaut True.
    - sample (bool, optionnel): Si True, échantillonne les données. Par défaut True.

    Sorties:
    - tuple: (coverage_rate, average_answer_count, average_semantic_count)
        - coverage_rate (float): Proportion des éléments de test qui remplissent les critères (inclut tous en mode vanilla).
        - average_answer_count (float): Toujours 0.0 dans cette implémentation.
        - average_semantic_count (float): Nombre moyen d'éléments sémantiques par élément de test.
    """
    length = len(test_retrieved_scores)
    lens = np.linspace(0, length, kernel+1)
    test_retrieved_scores_list = [test_retrieved_scores[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_semantic_ids_list = [test_chatgpt_semantic_ids[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_chatgpt_probs_list = [test_chatgpt_probs[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    test_answers_list = [test_answers[int(lens[i]):int(lens[i+1])] for i in range(kernel)]
    
    processes = []
    shared_includes = Value('f', 0.0)
    shared_semantic_counts = Value('f', 0.0)

    for i in range(0, kernel):
        p = multiprocessing.Process(
            target=_evaluate_worker,
            args=(i, test_retrieved_scores_list, test_answers_list,
                  test_chatgpt_semantic_ids_list, test_chatgpt_probs_list,
                  0.0, 0.0, scorer, cluster,
                  shared_includes, shared_semantic_counts, True))
        processes.append(p)
        p.start()

    for process in processes:
        process.join()
        
    return shared_includes.value/length, 0.0, shared_semantic_counts.value/length

w1 = Real(name='w1', low=0.0, high=1.0)
w2 = Real(name='w2', low=0.0, high=1.0)

def softmax(vec):
    """
    Calcule la softmax d'un vecteur.

    Entrées:
    - vec (array-like): Vecteur d'entrée.

    Sorties:
    - ndarray: Probabilités softmax du vecteur d'entrée.
    """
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
    """
    Fonction objectif pour l'optimisation, calcule le comptage moyen sémantique pour la méthode TRAC.

    Entrées:
    - w1 (float): Paramètre de poids 1.
    - w2 (float): Paramètre de poids 2.

    Sorties:
    - float: Comptage moyen sémantique (à minimiser).
    """
    weights = softmax(np.array([w1, w2])).reshape(-1, 1)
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
                       retrieved_thr, chatgpt_qa_thr, scorer=scorer,
                       cluster=True)
    coverage = np.mean(results[0])
    average_answer = np.mean(results[1])
    average_semantic = np.mean(results[2])
    return average_semantic

@use_named_args(dimensions=dimensions)
def objective_pac(w1, w2):
    """
    Fonction objectif pour l'optimisation PAC, calcule le comptage moyen sémantique pour la méthode PAC-TRAC.

    Entrées:
    - w1 (float): Paramètre de poids 1.
    - w2 (float): Paramètre de poids 2.

    Sorties:
    - float: Comptage moyen sémantique (à minimiser).
    """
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
    results = evaluate(cal_second_retrieved_scores, cal_second_queries, 
                       cal_second_answers, cal_second_chatgpt_answers, \
                       cal_second_chatgpt_semantic_ids, cal_second_chatgpt_probs, 
                       retrieved_thr, chatgpt_qa_thr, scorer=scorer,
                       cluster=True)
    coverage = np.mean(results[0])
    average_answer = np.mean(results[1])
    average_semantic = np.mean(results[2])
    return average_semantic


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='nq')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--semantic', type=bool, default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fewshot', action='store_true')
    parser.add_argument('--max_samples', type=int, default=0,
                        help='Limit number of records to use (0 means no limit)')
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

    if args.semantic:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        # setup semantic model
        semantic_tokenizer = \
            AutoTokenizer.from_pretrained("microsoft/deberta-large-mnli")
        semantic_model = \
            AutoModelForSequenceClassification.from_pretrained(
                "microsoft/deberta-large-mnli"
            ).cuda()

    if args.fewshot:
        retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc = \
            read_chatgpt_results("nq_fewshot")
    else:
        retrieved_scores, retrieved_true_scores, queries, answers, chatgpt_true_scores, chatgpt_answers, chatgpt_passages, chatgpt_semantics, chatgpt_occurances, chatgpt_semantic_ids, chatgpt_probs, retrieved_scores_unc, retrieved_true_scores_unc, queries_unc, answers_unc, passages_unc, chatgpt_true_scores_unc, chatgpt_answers_unc, chatgpt_occurances_unc, chatgpt_semantic_ids_unc, chatgpt_probs_unc = \
            read_chatgpt_results(task)

    if args.max_samples > 0:
        max_samples = min(args.max_samples, len(retrieved_scores))
        def limit(data):
            return data[:max_samples]

        retrieved_scores = limit(retrieved_scores)
        retrieved_true_scores = limit(retrieved_true_scores)
        queries = limit(queries)
        answers = limit(answers)
        chatgpt_true_scores = limit(chatgpt_true_scores)
        chatgpt_answers = limit(chatgpt_answers)
        chatgpt_passages = limit(chatgpt_passages)
        chatgpt_semantics = limit(chatgpt_semantics)
        chatgpt_occurances = limit(chatgpt_occurances)
        chatgpt_semantic_ids = limit(chatgpt_semantic_ids)
        chatgpt_probs = limit(chatgpt_probs)
        retrieved_scores_unc = limit(retrieved_scores_unc)
        retrieved_true_scores_unc = limit(retrieved_true_scores_unc)
        queries_unc = limit(queries_unc)
        answers_unc = limit(answers_unc)
        passages_unc = limit(passages_unc)
        chatgpt_true_scores_unc = limit(chatgpt_true_scores_unc)
        chatgpt_answers_unc = limit(chatgpt_answers_unc)
        chatgpt_occurances_unc = limit(chatgpt_occurances_unc)
        chatgpt_semantic_ids_unc = limit(chatgpt_semantic_ids_unc)
        chatgpt_probs_unc = limit(chatgpt_probs_unc)

    if task == 'bio':
        task='bio'
        all_queries, contexts, gold_answers = tasks.bio_dpr(task=task).load_dataset()
    else:
        dataset_dpr = tasks.RQA_dpr(task)
        elements = dataset_dpr.elements
        all_queries = [element['question'] for element in elements]
    answers = []
    if task == 'bio':
        for query in queries:
            idx = all_queries.index(query)
            answers.append(gold_answers[idx])
    else:
        for query in queries:
            idx = all_queries.index(query)
            answers.append(elements[idx]['answers'])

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
    if task == 'bio':
        # cal_first_retrieved_true_scores = [np.max(scores) for scores in cal_first_retrieved_true_scores]
        tmp = []
        for scores in cal_first_retrieved_true_scores:
            tmp.extend(scores)
        cal_first_retrieved_true_scores = tmp
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=args.alpha/2)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=args.alpha/2)

    if task == 'bio':
        # cal_second_retrieved_true_scores = [np.max(scores) for scores in cal_second_retrieved_true_scores]
        tmp = []
        for scores in cal_second_retrieved_true_scores:
            tmp.extend(scores)
        cal_second_retrieved_true_scores = tmp
    retrieved_coverage = np.mean(np.array(cal_second_retrieved_true_scores) >= retrieved_thr)
    cal_second_scores = []
    for scores in cal_second_chatgpt_true_scores:
        cal_second_scores.append(np.max(scores))
    qa_coverage = np.mean(np.array(cal_second_scores) >= chatgpt_qa_thr)
    print('retrieval coverage', retrieved_coverage)
    print('qa coverage', qa_coverage)

    if task == 'bio':
        # test_retrieved_true_scores = [np.max(scores) for scores in test_retrieved_true_scores]
        tmp = []
        for scores in test_retrieved_true_scores:
            tmp.extend(scores)
        test_retrieved_true_scores = tmp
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

    weights = softmax(result.x).reshape(-1, 1)
    alpha_retrieve = alpha * weights[0]
    alpha_qa = alpha * weights[1]

    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
    results_TRAC = evaluate(
        test_retrieved_scores, test_queries,
        test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        retrieved_thr, chatgpt_qa_thr, scorer=scorer,
        cluster=True)

    print('TRAC')
    print('Desired coverage rate', 1-args.alpha)
    print('Coverage', np.mean(results_TRAC[0]))
    # print('Average answer', np.mean(results[1]))
    print('Average semantic', np.mean(results_TRAC[2]))

    results_dict["TRAC_coverage"] = np.mean(results_TRAC[0])
    results_dict["TRAC_average_semantic"] = np.mean(results_TRAC[2])

    alpha_retrieve = alpha * (1/2.0)
    alpha_qa = alpha * (1/2.0)
    retrieved_thr = utils.compute_threshold(cal_first_retrieved_true_scores, alpha=alpha_retrieve)
    cal_first_scores = []
    for scores in cal_first_chatgpt_true_scores:
        cal_first_scores.append(np.max(scores))
    chatgpt_qa_thr = utils.compute_threshold(cal_first_scores, alpha=alpha_qa)
    results_Bonf = evaluate(
        test_retrieved_scores, test_queries,
        test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        retrieved_thr, chatgpt_qa_thr, scorer=scorer,
        cluster=True)
    print('Bonf')
    print('Desired coverage rate', 1-args.alpha)
    print('Coverage', np.mean(results_Bonf[0]))
    print('Average semantic', np.mean(results_Bonf[2]))

    results_dict["Bonf_coverage"] = np.mean(results_Bonf[0])
    results_dict["Bonf_average_semantic"] = np.mean(results_Bonf[2])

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
        test_retrieved_scores, test_queries,
        test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs,
        retrieved_thr, chatgpt_qa_thr, scorer=scorer,
        cluster=True)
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
        test_retrieved_scores, test_queries,
        test_answers, test_chatgpt_answers, 
        test_chatgpt_semantic_ids, test_chatgpt_probs, 
        retrieved_thr, chatgpt_qa_thr, scorer=scorer,
        cluster=True)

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
        chatgpt_semantic_ids, chatgpt_probs, scorer=scorer,
        cluster=True)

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
    
    with open("../collected_results/chatgpt_results_new.txt", "a") as f:
        json.dump(results_dict, f)
        f.write('\n')