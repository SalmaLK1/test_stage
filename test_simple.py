"""
TEST SIMPLE - Les 3 fonctions principales
"""

import sys
import os
import numpy as np

# Ajouter le chemin pour importer traq_chatgpt
root_dir = os.path.dirname(__file__)
traq_dir = os.path.join(root_dir, 'run', 'traq')
sys.path.insert(0, traq_dir)

try:
    import traq_chatgpt as tc
    print("Module traq_chatgpt importé\n")
except ImportError as e: 
    print(f"Impossible d'importer traq_chatgpt: {e}")
    sys.exit(1)


def test_coverage():
    """TEST 1: coverage() - Vérifier les seuils"""
    print("=" * 60)
    print("TEST 1: coverage() - Vérifier les seuils")
    print("=" * 60)

    
    # Données simples (3 requêtes)
    retrieved_true = [0.95, 0.4, 0.85]
    chatgpt_true = [[0.8, 0.9], [0.6, 0.7], [0.75, 0.82]]
    
    # Appel
    result = tc.coverage(retrieved_true, chatgpt_true, 0.5, 0.5)
    
    print(f"Entrées:")
    print(f"  retrieved_true_scores = {retrieved_true}")
    print(f"  chatgpt_true_scores = {chatgpt_true}")
    print(f"  retrieved_thr = 0.5")
    print(f"  qa_thr = 0.5")
    print(f"\nRésultat: {list(result)}")
    print(f"Couverture: {np.mean(result):.0%}")
    print()


def test_softmax():
    """TEST 2: softmax() - Normaliser en probabilités"""
    print("=" * 60)
    print("TEST 2: softmax() - Normaliser en probabilités")
    print("=" * 60)
    
    vec = np.array([1.0, 0.0])
    result = tc.softmax(vec)
    
    print(f"Entrée: {vec}")
    print(f"Résultat: [{result[0]:.3f}, {result[1]:.3f}]")
    print(f"Somme: {np.sum(result):.3f}")
    print()


def test_read_data():
    """TEST 3: read_chatgpt_results() - Charger les données"""
    print("=" * 60)
    print("TEST 3: read_chatgpt_results() - Charger les données")
    print("=" * 60)
    
    # Essayer de charger
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'collected_data'))
    print(f"Cherchant les donnees dans: {data_dir}")
    print(f"Répertoire existe: {os.path.exists(data_dir)}")
    
    if os.path.exists(data_dir):
        try:
            data = tc.read_chatgpt_results('nq', dir=data_dir)
            print(f"Donnees 'nq' chargees!")
            print(f"  Taille du tuple: {len(data)} elements")
            
            retrieved_scores = data[0]
            print(f"  Nombre de requêtes: {len(retrieved_scores)}")
            print(f"  Type retrieved_scores: {type(retrieved_scores)}")
            
        except Exception as e:
            print(f"Erreur lors du chargement: {e}")
    else:
        print(f"Le repertoire {data_dir} n'existe pas")
        print(f"  Pour creer les donnees, vous avez besoin du script principal")
    print()





def main():
    print("\n")
    print("==============================")
    print("TESTS SIMPLES - TRAQ CORE FUNCTIONS")
    print("==============================")
    print()
    
    test_coverage()
    test_softmax()
    test_read_data()
  
    
    print("=" * 60)
    print("Tests termines!")
    print("=" * 60)


if __name__ == "__main__":
    main()
