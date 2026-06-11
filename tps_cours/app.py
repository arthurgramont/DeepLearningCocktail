# ==============================================================================
# 1. IMPORTATION DES MODULES
# ==============================================================================
from fastapi import FastAPI, UploadFile, File
import onnxruntime as ort
import numpy as np
from PIL import Image
import io

# ==============================================================================
# 2. INITIALISATION DE L'APPLICATION FASTAPI
# ==============================================================================
app = FastAPI(title="MNIST ONNX API")

# ==============================================================================
# 3. CHARGEMENT DU MODÈLE ONNX STANDALONE
# ==============================================================================
# Initialisation de la session de calcul ONNX Runtime sur le processeur (CPU)
session = ort.InferenceSession("mnist_standalone.onnx", providers=["CPUExecutionProvider"])

# Récupération automatique du nom de la clé d'entrée attendue par le graphe ONNX
input_name = session.get_inputs()[0].name

# ==============================================================================
# 4. ROUTE D'INFÉRENCE POST (RÉCEPTION ET PRÉDICTION)
# ==============================================================================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # A. Réception du flux binaire et ouverture de l'image
    image_bytes = await file.read()
    # .convert('L') : force la conversion de l'image en niveaux de gris (Grayscale)
    # C'est obligatoire car MNIST ne traite qu'un seul canal de couleur, contrairement au RGB (3 canaux)
    image = Image.open(io.BytesIO(image_bytes)).convert('L')

    # B. Prétraitement de l'image (Mise au format strict du dataset d'entraînement)
    image = image.resize((28, 28))                            # Redimensionnement en 28x28 pixels
    img_np = np.array(image, dtype=np.float32) / 255.0        # Normalisation des pixels sur la plage [0.0, 1.0]

    # Ajout des dimensions de Batch et de Canal : [Hauteur, Largeur] -> [Batch=1, Canal=1, Hauteur=28, Largeur=28]
    # Requis pour simuler le format NCHW attendu par le modèle PyTorch exporté
    img_np = np.expand_dims(img_np, axis=(0, 1))

    # C. Exécution de l'inférence avec ONNX Runtime
    # None spécifie que l'on souhaite récupérer l'intégralité des sorties du graphe
    outputs = session.run(None, {input_name: img_np})
    logits = outputs[0]                                       # Extraction du tableau des scores bruts

    # D. Extraction et formatage du résultat final
    # np.argmax localise l'index du score le plus élevé (ce qui correspond au chiffre prédit entre 0 et 9)
    prediction = int(np.argmax(logits, axis=1)[0])

    # Renvoi du résultat sous forme de dictionnaire (automatiquement converti en JSON par FastAPI)
    return {"prediction": prediction}