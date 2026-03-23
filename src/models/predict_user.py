import joblib
import pandas as pd
from src.utils.config import BASE_DIR
from src.models.predict import predict

def predict_from_csv(model, file_path):
    feature_names = joblib.load(BASE_DIR / 'models' / 'feature_names.pkl')
    X = pd.read_csv(file_path)
    X = X.reindex(columns=feature_names)

    return predict(model, X)
