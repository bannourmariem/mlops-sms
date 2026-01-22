import pandas as pd

def ingest_data() -> pd.DataFrame:
    """Charge le dataset depuis le dossier data/"""
    try:
        # Essayer UTF-8 d'abord
        df = pd.read_csv("data/sms_spam.csv")
    except UnicodeDecodeError:
        # Fallback à latin-1
        df = pd.read_csv("data/sms_spam.csv", encoding='latin-1')
    return df
