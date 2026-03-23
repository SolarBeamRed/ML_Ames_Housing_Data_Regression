import joblib
from src.models.train import train_model
from src.utils.config import MODEL_PATH

def save_model(X_train, y_train):
    model = train_model(X_train, y_train)
    joblib.dump(value=model, filename=MODEL_PATH)

def load_model():
    model = joblib.load(MODEL_PATH)
    return model