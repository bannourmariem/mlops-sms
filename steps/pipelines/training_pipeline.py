import mlflow
import mlflow.sklearn
import joblib
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from steps.ingest_data import ingest_data
from steps.preprocess_text import preprocess_text
from steps.train_model import train_model
from steps.evaluate_model import evaluate_model

def run_training_pipeline():
    """Pipeline d'entraînement avec MLFlow"""
    
    # Démarrer une run MLFlow
    mlflow.set_experiment("sms-spam-detection")
    
    with mlflow.start_run():
        # Étape 1: Ingestion des données
        print("📥 Ingestion des données...")
        df = ingest_data()
        mlflow.log_param("dataset_rows", len(df))
        
        # Étape 2: Prétraitement
        print("🔄 Prétraitement des données...")
        X_train, X_test, y_train, y_test, vectorizer = preprocess_text(df)
        mlflow.log_param("train_size", X_train.shape[0])
        mlflow.log_param("test_size", X_test.shape[0])
        mlflow.log_param("features", X_train.shape[1])
        
        # Sauvegarder le vectorizer
        os.makedirs("artifacts", exist_ok=True)
        vectorizer_path = "artifacts/vectorizer.joblib"
        joblib.dump(vectorizer, vectorizer_path)
        mlflow.log_artifact(vectorizer_path)
        
        # Étape 3: Entraînement
        print("🚀 Entraînement du modèle...")
        model = train_model(X_train, y_train)
        
        # Étape 4: Évaluation
        print("📊 Évaluation du modèle...")
        metrics = evaluate_model(model, X_test, y_test)
        
        # Logger les métriques
        mlflow.log_metrics(metrics)
        
        # Logger le modèle
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name="sms-spam-classifier"
        )
        
        # Sauvegarder aussi le modèle en local
        model_path = "artifacts/model.joblib"
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path)
        
        print("✅ Pipeline complété avec succès!")
        print(f"Model URI: {mlflow.get_artifact_uri('model')}")

if __name__ == "__main__":
    run_training_pipeline()
