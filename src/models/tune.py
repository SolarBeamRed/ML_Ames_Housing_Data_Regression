import optuna
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from src.features.preprocess import build_preprocessor
from src.features.clean import InitialCleaner

def tune_model(X_train, y_train):
    def objective(trial):
        model_name = trial.suggest_categorical('model_name', ['DT', 'RF', 'GB', 'SVR', 'KNN'])

        if model_name == 'DT':
            max_depth = trial.suggest_int('max_depth', 3, 50)
            min_samples_split = trial.suggest_int('min_samples_split', 20, 50)
            max_features = trial.suggest_float('max_features', 0.2, 1.0)

            model = DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                max_features=max_features
            )

        elif model_name == 'RF':
            n_estimators = trial.suggest_int('n_estimators', 20, 400)
            max_samples = trial.suggest_float('max_samples', 0.2, 0.8)
            max_depth = trial.suggest_int('max_depth', 3, 50)
            min_samples_split = trial.suggest_int('min_samples_split', 20, 50)
            max_features = trial.suggest_float('max_features', 0.2, 1.0)

            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_samples=max_samples,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                max_features=max_features
            )

        elif model_name == 'GB':
            learning_rate = trial.suggest_float('learning_rate', 0.001, 0.4)
            n_estimators = trial.suggest_int('n_estimators', 5, 300)

            model = GradientBoostingRegressor(
                learning_rate=learning_rate,
                n_estimators=n_estimators
            )

        elif model_name == 'SVR':
            C = trial.suggest_float('C', 0.1, 100)
            kernel = trial.suggest_categorical('kernel', ['rbf', 'sigmoid', 'poly'])
            if kernel == 'poly':
                degree = trial.suggest_int('degree', 2, 10)
            else:
                degree = 3
            gamma = trial.suggest_float('gamma', 1e-4, 1, log=True)

            model = SVR(
                C=C,
                kernel=kernel,
                degree=degree,
                gamma=gamma
            )

        elif model_name == 'KNN':
            n_neighbors = trial.suggest_int('n_neighbors', 2, 40)
            p = trial.suggest_int('p', 1, 2)
            weights = trial.suggest_categorical('weights', ['uniform', 'distance'])

            model = KNeighborsRegressor(
                n_neighbors=n_neighbors,
                p=p,
                weights=weights
            )
        cleaner = InitialCleaner()
        preprocessing = build_preprocessor(X_train)
        pipeline = make_pipeline(cleaner, preprocessing, model)

        score = cross_val_score(pipeline, X_train, y_train, cv=4, scoring='neg_root_mean_squared_error', n_jobs=1).mean()
        return -score

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler())
    study.optimize(objective, n_trials=50, n_jobs=-1, show_progress_bar=False)

    return study.best_params