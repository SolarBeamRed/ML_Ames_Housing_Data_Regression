from src.features.clean import InitialCleaner
from src.features.preprocess import build_preprocessor

def predict(model, X_test):
    y_pred = model.predict(X_test)

    return y_pred