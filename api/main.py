# api/main.py
from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.pyfunc
import joblib
import os

# Configuration du modèle
MODEL_PATH = "artifacts/model.joblib"
VECTORIZER_PATH = "artifacts/vectorizer.joblib"

# Créer l'app FastAPI
app = FastAPI(title="SMS Spam Prediction API")

# Définir la structure des données d'entrée
class SMSInput(BaseModel):
    text: str

# Charger le modèle et le vectorizer
model = None
vectorizer = None

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("✅ Modèle et vectorizer chargés avec succès")
else:
    print(f"⚠️ Modèle ou vectorizer non trouvés")
    print(f"   Modèle: {MODEL_PATH}")
    print(f"   Vectorizer: {VECTORIZER_PATH}")

@app.get("/health")
def health_check():
    """Vérifier la santé de l'API"""
    status = "ready" if model is not None else "not_ready"
    return {"status": status}

# Endpoint de prédiction
@app.post("/predict")
def predict_sms(data: SMSInput):
    if model is None or vectorizer is None:
        return {"error": "Modèle ou vectorizer non chargé"}
    
    # Transformer le texte avec le vectorizer
    X = vectorizer.transform([data.text])
    
    # Faire la prédiction
    prediction = model.predict(X)
    prediction_label = "spam" if prediction[0] == 1 else "ham"
    
    return {
        "text": data.text,
        "prediction": prediction_label,
        "confidence": float(model.predict_proba(X).max())
    }

