from sklearn.metrics import root_mean_squared_error, r2_score
from src.models.predict import predict

def evaluate_model(model, X, y):
    y_pred = predict(model, X)
    rmse = root_mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    return rmse, r2