# ==============================================================================
# 1. IMPORTATION DES MODULES
# ==============================================================================
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
from PIL import Image
import io

# ==============================================================================
# 2. INITIALISATION DE L'APPLICATION FASTAPI
# ==============================================================================
app = FastAPI(title="API Intelligent Cocktail Shaker")

# Configuration du CORS (Cross-Origin Resource Sharing)
# Permet à ton interface web (HTML/JS) de communiquer avec l'API sans blocage de sécurité
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # Autorise toutes les origines web à requêter l'API
    allow_credentials=True,
    allow_methods=["*"],           # Autorise toutes les méthodes HTTP (GET, POST, etc.)
    allow_headers=["*"],           # Autorise tous les en-têtes HTTP
)

# ==============================================================================
# 3. CHARGEMENT DU MODÈLE ONNX RUNTIME
# ==============================================================================
# Initialisation de la session de calcul avec le processeur de la machine
session = ort.InferenceSession("./frontend/cocktail_model.onnx", providers=["CPUExecutionProvider"])

# Récupération automatique des clés textuelles requises pour l'entrée et la sortie du modèle
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# ==============================================================================
# 4. CONFIGURATION DES CLASSES ET DES RECETTES
# ==============================================================================
# Liste ordonnée des classes du modèle (doit correspondre exactement à l'ordre alphabétique de l'entraînement)
CLASSES = [
    "apple", "banana", "beetroot", "bell pepper", "cabbage", "capsicum", "carrot", 
    "cauliflower", "chilli pepper", "corn", "cucumber", "eggplant", "garlic", 
    "ginger", "grapes", "jalepeno", "kiwi", "lemon", "lettuce", "mango", "onion", 
    "orange", "paprika", "pear", "peas", "pineapple", "pomegranate", "potato", 
    "raddish", "soy beans", "spinach", "sweetcorn", "sweet potato", "tomato", 
    "turnip", "watermelon"
]

# Dictionnaire associant chaque ingrédient à sa suggestion de recette en anglais
COCKTAIL_RECIPES = {
    "apple": "Fresh Apple Cocktail: Mix 1 green apple, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with an apple slice.",
    "banana": "Banana Cocktail: Blend 1 ripe banana, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a banana slice.",
    "beetroot": "Beetroot Cocktail: Blend 1 small cooked beetroot, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a beetroot slice.",
    "bell pepper": "Bell Pepper Cocktail: Blend 1/2 red bell pepper, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a bell pepper slice.",
    "cabbage": "Cabbage Cocktail: Blend 1 kale leaf, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a kale leaf.",
    "capsicum": "Capsicum Cocktail: Blend 1/2 red capsicum, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a capsicum slice.",
    "carrot": "Carrot Cocktail: Blend 1 medium carrot, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a carrot slice.",
    "cauliflower": "Cauliflower Cocktail: Blend 1 small cooked cauliflower floret, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "chilli pepper": "Chilli Pepper Cocktail: Blend 1 small red chilli (seeded), 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "corn": "Corn Cocktail: Blend cooked corn kernels, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Garnish with corn kernels.",
    "cucumber": "Cucumber Cocktail: Blend 1 fresh cucumber, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a cucumber slice.",
    "eggplant": "Eggplant Cocktail: Blend 1 small cooked eggplant, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "garlic": "Garlic Cocktail: Blend 1 roasted garlic clove, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "ginger": "Ginger Cocktail: Blend a small piece of fresh ginger, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "grapes": "Grapes Cocktail: Blend 10 red grapes, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Garnish with grapes.",
    "jalepeno": "Jalapeno Cocktail: Blend 1 small jalapeno (seeded), 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "kiwi": "Kiwi Cocktail: Blend 1 peeled kiwi, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a kiwi slice.",
    "lemon": "Lemon Cocktail: Blend 1 peeled lemon, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a lemon slice.",
    "lettuce": "Lettuce Cocktail: Blend 1 romaine lettuce leaf, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "mango": "Mango Cocktail: Blend 1 peeled mango, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a mango slice.",
    "onion": "Onion Cocktail: Blend 1 small roasted red onion, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "orange": "Orange Cocktail: Blend 1 peeled orange, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with an orange slice.",
    "paprika": "Paprika Cocktail: Mix 1/2 teaspoon of sweet paprika, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "pear": "Pear Cocktail: Blend 1 peeled pear, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a pear slice.",
    "peas": "Peas Cocktail: Blend 1/2 cup of cooked green peas, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "pineapple": "Pineapple Cocktail: Blend 1 pineapple slice, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "pomegranate": "Pomegranate Cocktail: Blend 1/2 cup of pomegranate seeds, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "potato": "Potato Cocktail: Blend 1 small cooked potato, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "raddish": "Radish Cocktail: Blend 3 fresh radishes, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "soy beans": "Soy Beans Cocktail: Blend 1/2 cup of cooked soybeans, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "spinach": "Spinach Cocktail: Blend a handful of fresh spinach, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "sweetcorn": "Sweetcorn Cocktail: Blend cooked sweetcorn kernels, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "sweet potato": "Sweet Potato Cocktail: Blend 1 small cooked sweet potato, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "tomato": "Tomato Cocktail: Blend 1 ripe tomato, 30ml lemon juice, 15ml sugar syrup, and 60ml soda. Serve with a tomato slice.",
    "turnip": "Turnip Cocktail: Blend 1 small cooked turnip, 30ml lemon juice, 15ml sugar syrup, and 60ml soda.",
    "watermelon": "Watermelon Cocktail: Blend 1 slice of fresh watermelon, 30ml lemon juice, 15ml sugar syrup, and 60ml soda."
}

# ==============================================================================
# 5. FONCTION MATHÉMATIQUE SOFTMAX
# ==============================================================================
# Convertit les scores bruts (logits) du modèle en probabilités comprises entre 0 et 1
def softmax(logits):
    max_logit = np.max(logits)                        # Évite les erreurs de dépassement de capacité (overflow)
    exp_logits = np.exp(logits - max_logit)           # Calcul de l'exponentielle pour chaque score
    return exp_logits / np.sum(exp_logits)            # Normalisation pour que la somme totale soit égale à 1.0

# ==============================================================================
# 6. ROUTE D'INFÉRENCE POST (RÉCEPTION ET TRAITEMENT)
# ==============================================================================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # A. Réception et chargement du fichier binaire de l'image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB') # Force la conversion en trois canaux RVB
    
    # B. Étape de prétraitement ImageNet (Doit calquer exactement l'entraînement)
    image = image.resize((224, 224))                          # Redimensionnement au format MobileNet
    img_np = np.array(image, dtype=np.float32) / 255.0        # Conversion en tableau NumPy et mise à l'échelle (0.0-1.0)
    
    # Restructuration des axes : Passage de la structure HWC [Hauteur, Largeur, Canaux] à CHW [Canaux, Hauteur, Largeur]
    img_np = np.transpose(img_np, (2, 0, 1))
    
    # Application de la normalisation ImageNet (Soustraction de la moyenne et division par l'écart-type)
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    img_np = (img_np - mean) / std

    img_np = img_np.astype(np.float32)
    
    # Ajout d'une dimension supplémentaire pour simuler un paquet : NCHW [Batch=1, Canaux=3, Hauteur=224, Largeur=224]
    img_np = np.expand_dims(img_np, axis=0)
    
    # C. Exécution de la prédiction via ONNX Runtime
    outputs = session.run([output_name], {input_name: img_np})
    logits = outputs[0][0]                                    # Extraction du tableau brut de scores
    probabilities = softmax(logits)                           # Transformation des scores en pourcentages
    
    # D. Traitement des résultats de l'analyse
    max_idx = int(np.argmax(probabilities))                    # Identification de l'index ayant le pourcentage le plus fort
    confidence = float(probabilities[max_idx])                 # Récupération du taux de confiance associé
    detected_item = CLASSES[max_idx]                          # Association de l'index au nom de l'ingrédient
    
    # Arbitrage basé sur un seuil de confiance minimum de 60%
    if confidence > 0.60:
        return {
            "ingredient": detected_item,
            "confidence": f"{confidence * 100:.0f}%",
            "recipe": COCKTAIL_RECIPES[detected_item]
        }
    else:
        return {
            "ingredient": "Unknown",
            "confidence": f"{confidence * 100:.0f}%",
            "recipe": "Please bring the ingredient closer to the camera."
        }