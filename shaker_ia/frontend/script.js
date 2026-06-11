// ==============================================================================
// 1. INITIALISATION DES ÉLÉMENTS DU DOM
// ==============================================================================
// Capture des liens vers les composants HTML de la vidéo et du canvas
const video = document.getElementById('webcam');
const canvas = document.getElementById('resizeCanvas');
const ctx = canvas.getContext('2d');

// Variable globale pour stocker la session d'inférence ONNX Runtime
let session = null;

// ==============================================================================
// 2. DÉFINITION DES CLASSES DU MODÈLE ET DES RECETTES
// ==============================================================================
// Liste ordonnée des catégories cibles correspondant à la structure de l'entraînement
const CLASSES = [
    "apple", "banana", "beetroot", "bell pepper", "cabbage", "capsicum", "carrot", 
    "cauliflower", "chilli pepper", "corn", "cucumber", "eggplant", "garlic", 
    "ginger", "grapes", "jalepeno", "kiwi", "lemon", "lettuce", "mango", "onion", 
    "orange", "paprika", "pear", "peas", "pineapple", "pomegranate", "potato", 
    "raddish", "soy beans", "spinach", "sweetcorn", "sweet potato", "tomato", 
    "turnip", "watermelon"
]; 

// Dictionnaire contenant les instructions de recettes pour chaque classe d'ingrédients
const COCKTAIL_RECIPES = {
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
};

// ==============================================================================
// 3. INITIALISATION DE LA WEBCAM
// ==============================================================================
// Demande l'autorisation d'accéder au flux vidéo de la caméra frontale par défaut
async function startWebcam() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ 
            video: { width: { ideal: 400 }, height: { ideal: 400 }, facingMode: "user" } 
        });
        video.srcObject = stream;                          // Associe le flux vidéo à l'élément HTML video
        updateStatus("Loading AI model...", "#38bdf8");     // Met à jour le texte de statut dans l'interface
        loadModel();                                       // Déclenche le chargement du modèle ONNX
    } catch (err) {
        updateStatus("Cannot access webcam: " + err.message, "#ef4444");
    }
}

// ==============================================================================
// 4. CHARGEMENT DE LA SESSION ONNX RUNTIME
// ==============================================================================
// Instancie le modèle de calcul en s'appuyant sur l'environnement d'exécution WebAssembly
async function loadModel() {
    try {
        session = await ort.InferenceSession.create('./cocktail_model.onnx', { executionProviders: ['wasm'] });
        updateStatus("AI Ready! Show your ingredients", "#10b981");
        
        // Déclenche l'extraction et l'analyse de l'image en boucle toutes les 800 millisecondes
        setInterval(analyzeFrame, 800);
    } catch (e) {
        updateStatus("AI initialization error: " + e.message, "#ef4444");
        console.error(e);
    }
}

// Modifie le contenu textuel et la couleur de l'élément de statut de l'interface
function updateStatus(text, color) {
    const statusDiv = document.getElementById('status');
    statusDiv.innerText = text;
    statusDiv.style.color = color;
}

// Fonction Softmax pour transformer un vecteur de scores bruts en distribution de pourcentages
function softmax(logits) {
    const maxLogit = Math.max(...logits);
    const scores = logits.map(l => Math.exp(l - maxLogit));
    const sumScores = scores.reduce((a, b) => a + b, 0);
    return scores.map(s => s / sumScores);
}

// ==============================================================================
// 5. CAPTURE DE FRAME ET ENVOI À L'API DE PRODUCTION
// ==============================================================================
async function analyzeFrame() {
    // Dessine l'image actuelle de la webcam dans le rectangle du canvas masqué en 224x224
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    // Convertit les données graphiques du canvas en un objet binaire Blob (Fichier image virtuel)
    canvas.toBlob(async (blob) => {
        if (!blob) return;
        
        // Encapsule le fichier binaire dans un corps de requête HTTP standardisé (FormData)
        const formData = new FormData();
        formData.append("file", blob, "webcam_frame.png");
        
        try {
            // Envoie la requête POST asynchrone au conteneur de l'API FastAPI Docker (Port 8000)
            const response = await fetch("http://localhost:8000/predict", {
                method: "POST",
                body: formData
            });
            
            const data = await response.json();
            
            // Évalue la réponse pour structurer la mise à jour des balises HTML de l'interface utilisateur
            if (data.ingredient !== "Unknown") {
                document.getElementById('detected-item').innerText = `${data.ingredient} (${data.confidence})`;
                document.getElementById('recipe').innerText = data.recipe;
            } else {
                document.getElementById('detected-item').innerText = "-";
                document.getElementById('recipe').innerText = data.recipe;
            }
            
        } catch (err) {
            console.error("API connection error: ", err);
        }
    }, 'image/png'); // Déclaration du format d'encodage de la capture d'image
}

// Lance la procédure globale dès l'initialisation du cycle de vie de la page web
startWebcam();