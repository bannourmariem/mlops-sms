from sklearn.naive_bayes import MultinomialNB

def train_model(X_train, y_train) -> MultinomialNB:
    """Entraîne un modèle Naive Bayes"""
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model
