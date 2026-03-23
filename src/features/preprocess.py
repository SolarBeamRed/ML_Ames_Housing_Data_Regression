import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder

def to_string(X):
    return X.astype(str)

def build_preprocessor(X):
    # Pipelines
    num_pipeline = make_pipeline(
        KNNImputer(n_neighbors=5, add_indicator=True),
        StandardScaler()
    )

    log_pipeline = make_pipeline(
        KNNImputer(n_neighbors=5, add_indicator=True),
        FunctionTransformer(np.log1p),
        StandardScaler()
    )

    cat_pipeline = make_pipeline(
        SimpleImputer(strategy='most_frequent'),
        FunctionTransformer(to_string),
        OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    )

    # Columns needing Function transformer as per EDA
    num_cols = X.select_dtypes(include=['number']).columns
    log_cols = ['Lot Area', 'Bsmt Unf SF', 'Total Bsmt SF', '1st Flr SF', 'Gr Liv Area', 'Open Porch SF']
    normal_num_cols = [col for col in num_cols if col not in log_cols]
    cat_cols = X.select_dtypes(include=['object']).columns

    # Column Transformer
    preprocessing = ColumnTransformer([
        ('normal_numeric', num_pipeline, normal_num_cols),
        ('log_numeric', log_pipeline, log_cols),
        ('categorical', cat_pipeline, cat_cols)
    ])

    return preprocessing