import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

def preprocess_text(df: pd.DataFrame):
    """Prépare les données pour l'entraînement"""
    # Sélectionner les colonnes pertinentes (v1=label, v2=text)
    # Supprimer les colonnes vides
    df = df[['v1', 'v2']].dropna()
    df.columns = ['label', 'text']
    
    X = df['text']  # colonne texte
    y = df['label']  # colonne label (spam/ham)
    
    # Convertir en binaire (spam=1, ham=0)
    y = (y == 'spam').astype(int)
    
    # Convertir le texte en features
    vectorizer = CountVectorizer()
    X_vec = vectorizer.fit_transform(X)
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, vectorizer
