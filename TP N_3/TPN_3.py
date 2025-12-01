import pandas as pd
import numpy as np
from itertools import combinations
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset : Transactions d'une maison de vente de parcs informatiques
dataset = [
    ['Ordinateur Portable', 'Souris', 'Clavier', 'Antivirus'],
    ['Ordinateur Bureau', 'Écran 24"', 'Clavier', 'Souris', 'Office 365'],
    ['Ordinateur Portable', 'Sacoche', 'Souris', 'Antivirus'],
    ['Tablette', 'Étui', 'Stylet', 'Office 365'],
    ['Ordinateur Bureau', 'Écran 27"', 'Clavier Mécanique', 'Souris Gaming'],
    ['Ordinateur Portable', 'Souris', 'Antivirus', 'Office 365'],
    ['Serveur', 'Switch', 'Câbles RJ45', 'Antivirus Serveur'],
    ['Ordinateur Portable', 'Clavier', 'Souris', 'Webcam'],
    ['Tablette', 'Clavier Bluetooth', 'Office 365'],
    ['Ordinateur Bureau', 'Écran 24"', 'Clavier', 'Souris'],
    ['Ordinateur Portable', 'Sacoche', 'Souris Gaming'],
    ['Workstation', 'Écran 32"', 'Clavier Mécanique', 'Souris Précision'],
    ['Ordinateur Portable', 'Dock Station', 'Écran 24"'],
    ['Tablette', 'Stylet', 'Office 365', 'Antivirus'],
    ['Ordinateur Bureau', 'Clavier', 'Souris', 'Enceintes']
]

print("🏢 MAISON DE VENTE DE PARCS INFORMATIQUES")
print("📊 Dataset des transactions clients:")
for i, transaction in enumerate(dataset, 1):
    print(f"Transaction {i:2d}: {transaction}")

# Fonctions pour l'algorithme Apriori
def get_item_support(dataset, itemset):
    """Calcule le support d'un itemset"""
    count = 0
    for transaction in dataset:
        if all(item in transaction for item in itemset):
            count += 1
    return count / len(dataset)

def get_frequent_itemsets(dataset, min_support):
    """Trouve les itemsets fréquents"""
    # Compter tous les items individuels
    item_counts = defaultdict(int)
    for transaction in dataset:
        for item in transaction:
            item_counts[frozenset([item])] += 1
    
    # Filtrer par support minimum
    frequent_itemsets = {}
    k = 1
    frequent_itemsets[k] = {}
    
    for itemset, count in item_counts.items():
        support = count / len(dataset)
        if support >= min_support:
            frequent_itemsets[k][itemset] = support
    
    # Générer les itemsets de taille supérieure
    k = 2
    while frequent_itemsets[k-1]:
        frequent_itemsets[k] = {}
        candidates = set()
        
        # Générer candidats
        itemsets_prev = list(frequent_itemsets[k-1].keys())
        for i in range(len(itemsets_prev)):
            for j in range(i+1, len(itemsets_prev)):
                candidate = itemsets_prev[i].union(itemsets_prev[j])
                if len(candidate) == k:
                    candidates.add(candidate)
        
        # Calculer support des candidats
        for candidate in candidates:
            support = get_item_support(dataset, candidate)
            if support >= min_support:
                frequent_itemsets[k][candidate] = support
        
        k += 1
    
    return frequent_itemsets

def generate_rules(frequent_itemsets, min_confidence):
    """Génère les règles d'association"""
    rules = []
    
    for k in range(2, len(frequent_itemsets)):
        for itemset, support in frequent_itemsets[k].items():
            items = list(itemset)
            
            # Générer toutes les règles possibles
            for i in range(1, len(items)):
                for antecedent in combinations(items, i):
                    antecedent = set(antecedent)
                    consequent = itemset - antecedent
                    
                    if consequent:
                        # Support de l'antécédent
                        ant_support = get_item_support(dataset, antecedent)
                        
                        # Confiance
                        confidence = support / ant_support if ant_support > 0 else 0
                        
                        if confidence >= min_confidence:
                            rules.append((antecedent, consequent, support, confidence))
    
    return rules

def calculate_metrics(rules, dataset):
    """Calcule toutes les métriques demandées"""
    results = []
    
    for antecedent, consequent, support, confidence in rules:
        # Support du conséquent
        cons_support = get_item_support(dataset, consequent)
        
        # Lift
        lift = confidence / cons_support if cons_support > 0 else 0
        
        # Conviction
        if confidence == 1:
            conviction = float('inf')
        else:
            conviction = (1 - cons_support) / (1 - confidence) if confidence < 1 else 0
        
        # Leverage
        ant_support = get_item_support(dataset, antecedent)
        leverage = support - (ant_support * cons_support)
        
        results.append({
            'Règle': f"{set(antecedent)} → {set(consequent)}",
            'Support': round(support, 3),
            'Confiance': round(confidence, 3),
            'Lift': round(lift, 3),
            'Conviction': round(conviction, 3) if conviction != float('inf') else 'Inf',
            'Leverage': round(leverage, 3)
        })
    
    return results

# Paramètres pour l'analyse
min_support = 0.2
min_confidence = 0.6
min_lift = 1.2

print(f"\n🔧 PARAMÈTRES D'ANALYSE:")
print(f"Support minimum: {min_support}")
print(f"Confiance minimum: {min_confidence}")
print(f"Lift minimum: {min_lift}")

# Exécution de l'algorithme Apriori
print(f"\n🔄 EXÉCUTION DE L'ALGORITHME APRIORI...")

# Étape 1: Trouver les itemsets fréquents
frequent_itemsets = get_frequent_itemsets(dataset, min_support)

print(f"\n📈 ITEMSETS FRÉQUENTS TROUVÉS:")
for k in frequent_itemsets:
    if frequent_itemsets[k]:
        print(f"\nTaille {k}:")
        for itemset, support in frequent_itemsets[k].items():
            print(f"  {set(itemset)}: Support = {support:.3f}")

# Étape 2: Générer les règles
rules = generate_rules(frequent_itemsets, min_confidence)

print(f"\n🎯 RÈGLES GÉNÉRÉES (confiance ≥ {min_confidence}):")
for antecedent, consequent, support, confidence in rules:
    print(f"  {set(antecedent)} → {set(consequent)}")
    print(f"     Support={support:.3f}, Confiance={confidence:.3f}")

# Étape 3: Calculer toutes les métriques
results = calculate_metrics(rules, dataset)

# Affichage des résultats
print(f"\n📊 TABLEAU DES MÉTRIQUES COMPLÈTES:")
print("="*100)
df_results = pd.DataFrame(results)
print(df_results.to_string(index=False))

# Filtrage avec les seuils demandés
print(f"\n🎯 PRÉDICTIONS AVEC SEUILS (Confiance ≥ 0.6 ET Lift ≥ 1.2):")
print("="*100)

filtered_rules = []
for result in results:
    if result['Confiance'] >= 0.6 and result['Lift'] >= 1.2:
        filtered_rules.append(result)

if filtered_rules:
    df_filtered = pd.DataFrame(filtered_rules)
    print(df_filtered.to_string(index=False))
    
    print(f"\n💡 INTERPRÉTATION DES RÈGLES FILTRÉES:")
    for i, rule in enumerate(filtered_rules, 1):
        antecedent = rule['Règle'].split('→')[0].strip()
        consequent = rule['Règle'].split('→')[1].strip()
        print(f"\n{i}. Règle: {antecedent} → {consequent}")
        print(f"   📈 Support: {rule['Support']} - Fréquence dans les transactions")
        print(f"   🤝 Confiance: {rule['Confiance']} - Fiabilité de la prédiction") 
        print(f"   🚀 Lift: {rule['Lift']} - Force de l'association")
        print(f"   💪 Conviction: {rule['Conviction']} - Dépendance entre les items")
        print(f"   📊 Leverage: {rule['Leverage']} - Impact de la règle")
else:
    print("Aucune règle ne satisfait les critères de filtrage.")

# Visualisation des résultats
print(f"\n📊 VISUALISATION DES RÉSULTATS:")

plt.figure(figsize=(15, 10))

# Graphique 1: Support des produits individuels
plt.subplot(2, 2, 1)
items_individual = []
supports_individual = []

for itemset, support in frequent_itemsets[1].items():
    items_individual.append(list(itemset)[0])
    supports_individual.append(support)

plt.barh(items_individual, supports_individual, color='lightblue')
plt.title('Support des Produits Individuels\n(Fréquence d\'apparition)')
plt.xlabel('Support')
plt.tight_layout()

# Graphique 2: Top des règles par confiance
if results:
    plt.subplot(2, 2, 2)
    top_rules = sorted(results, key=lambda x: x['Confiance'], reverse=True)[:5]
    rules_labels = [f"Règle {i+1}" for i in range(len(top_rules))]
    confidence_values = [rule['Confiance'] for rule in top_rules]
    
    plt.bar(rules_labels, confidence_values, color='lightgreen', alpha=0.7)
    plt.axhline(y=0.6, color='red', linestyle='--', label='Seuil confiance (0.6)')
    plt.title('Top 5 Règles par Confiance')
    plt.ylabel('Confiance')
    plt.legend()

# Graphique 3: Lift vs Confiance
if results:
    plt.subplot(2, 2, 3)
    lift_values = [rule['Lift'] for rule in results]
    confidence_values = [rule['Confiance'] for rule in results]
    
    plt.scatter(confidence_values, lift_values, alpha=0.6, color='coral', s=100)
    plt.axhline(y=1.2, color='red', linestyle='--', label='Lift seuil (1.2)')
    plt.axvline(x=0.6, color='blue', linestyle='--', label='Confiance seuil (0.6)')
    
    # Colorier les règles qui passent les deux seuils
    for i, rule in enumerate(results):
        if rule['Confiance'] >= 0.6 and rule['Lift'] >= 1.2:
            plt.scatter(rule['Confiance'], rule['Lift'], color='green', s=150, marker='*')
    
    plt.xlabel('Confiance')
    plt.ylabel('Lift')
    plt.title('Lift vs Confiance\n(★ = Règles sélectionnées)')
    plt.legend()

# Graphique 4: Analyse des produits les plus vendus ensemble
if frequent_itemsets.get(2):
    plt.subplot(2, 2, 4)
    itemsets_2 = list(frequent_itemsets[2].items())[:6]
    labels = [f"{list(itemset[0])[0]}\n&\n{list(itemset[0])[1]}" for itemset in itemsets_2]
    values = [itemset[1] for itemset in itemsets_2]
    
    plt.bar(labels, values, color='gold', alpha=0.7)
    plt.title('Top 6 Combinaisons de Produits\n(Itemsets de taille 2)')
    plt.ylabel('Support')
    plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.show()

# Analyse statistique détaillée
print(f"\n📈 ANALYSE STATISTIQUE DÉTAILLÉE:")
print(f"Nombre total de transactions: {len(dataset)}")
print(f"Nombre total de produits différents: {len(frequent_itemsets[1])}")
print(f"Nombre d'itemsets fréquents: {sum(len(itemsets) for itemsets in frequent_itemsets.values())}")
print(f"Nombre total de règles générées: {len(rules)}")
print(f"Nombre de règles après filtrage: {len(filtered_rules)}")

# Produits les plus populaires
print(f"\n🏆 PRODUITS LES PLUS POPULAIRES:")
top_products = sorted(frequent_itemsets[1].items(), key=lambda x: x[1], reverse=True)[:5]
for i, (itemset, support) in enumerate(top_products, 1):
    print(f"{i}. {list(itemset)[0]}: {support:.1%}")

# Prédictions et recommandations business
if filtered_rules:
    print(f"\n🎯 RECOMMANDATIONS BUSINESS:")
    
    best_rule = max(filtered_rules, key=lambda x: x['Confiance'])
    antecedent = best_rule['Règle'].split('→')[0].strip()
    consequent = best_rule['Règle'].split('→')[1].strip()
    
    print(f"🚀 MEILLEURE OPPORTUNITÉ DE VENTE CROISÉE:")
    print(f"   Quand un client achète {antecedent},")
    print(f"   il y a {best_rule['Confiance']*100:.1f}% de chances qu'il achète aussi {consequent}")
    print(f"   📊 Cette association est {best_rule['Lift']} fois plus forte qu'aléatoire")
    
    print(f"\n💡 STRATÉGIES MARKETING RECOMMANDÉES:")
    print(f"   1. Packages promotionnels: Créer des offres groupées {antecedent} + {consequent}")
    print(f"   2. Placement produit: Positionner {consequent} près des {antecedent} en magasin")
    print(f"   3. Campagnes email: Cibler les acheteurs de {antecedent} avec des offres sur {consequent}")
    print(f"   4. Recommendations site web: 'Les clients ayant acheté {antecedent} ont aussi acheté {consequent}'")

# Matrice des associations
print(f"\n🔗 MATRICE DES ASSOCIATIONS FORTES:")
if filtered_rules:
    association_matrix = []
    for rule in filtered_rules:
        antecedent = rule['Règle'].split('→')[0].strip('{}').replace("'", "")
        consequent = rule['Règle'].split('→')[1].strip('{}').replace("'", "")
        association_matrix.append({
            'Produit A': antecedent,
            'Produit B': consequent,
            'Confiance': rule['Confiance'],
            'Lift': rule['Lift']
        })
    
    df_association = pd.DataFrame(association_matrix)
    print(df_association.to_string(index=False))