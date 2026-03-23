import joblib
from src.features.preprocess import build_preprocessor
from src.features.clean import InitialCleaner
from src.utils.config import BASE_DIR
from sklearn.pipeline import make_pipeline
#Model
from sklearn.ensemble import GradientBoostingRegressor

def build_pipeline(X_train):
    joblib.dump(X_train.columns.to_list(), BASE_DIR / 'models' / 'feature_names.pkl')
    cleaner = InitialCleaner()
    X_clean = cleaner.transform(X_train)
    preprocessing = build_preprocessor(X_clean)
    model = make_pipeline(cleaner,
                          preprocessing,
                          GradientBoostingRegressor(
                              learning_rate=0.17452,
                              n_estimators=253,
                              random_state=42
                          )
            )
    return model

def train_model(X_train, y_train):
    model = build_pipeline(X_train)
    model.fit(X_train, y_train)
    print('Model trained')
    return model
