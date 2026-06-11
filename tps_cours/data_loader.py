# ==============================================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ==============================================================================
import seaborn as sns
import os

# ==============================================================================
# 2. GESTION DÉTERMINISTE DES CHEMINS D'ACCÈS (PORTABILITÉ)
# ==============================================================================
# __file__ correspond au chemin absolu du script Python en cours d'exécution
# os.path.dirname(__file__) extrait le dossier parent qui contient ce script
# Cela garantit que le fichier CSV sera créé au bon endroit, peu importe d'où tu lances la commande
OUTPUT_DIR = os.path.join(os.path.dirname(__file__))

# Construction du chemin complet vers le futur fichier cible "titanic.csv"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "titanic.csv")

# ==============================================================================
# 3. CHARGEMENT ET SAUVEGARDE DU DATASET
# ==============================================================================
# Récupération automatique du dataset de démonstration Titanic fourni par Seaborn
df = sns.load_dataset("titanic")

# Exportation des données vers un fichier CSV physique
# index=False supprime la colonne d'indexation numérique incrémentale générée par Pandas
df.to_csv(OUTPUT_PATH, index=False)

# ==============================================================================
# 4. AFFICHAGE DES SCORES D'EXPORT
# ==============================================================================
print(f"Dataset saved to: {OUTPUT_PATH}")
print(f"Dataset shape: {df.shape}")