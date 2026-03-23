import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class InitialCleaner(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.drop_cols = ['PID', 'Order', 'Alley', 'Misc Feature']
        self.fill_cat_cols = ['Fireplace Qu', 'Mas Vnr Type', 'Pool QC', 'Fence', 'Garage Type', 'Garage Finish', 'Garage Cond', 'Garage Qual']
        self.fill_num_cols = ['Garage Yr Blt', 'Garage Area', 'Garage Cars']

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X = X.drop(self.drop_cols, axis=1)
        X[self.fill_cat_cols] = X[self.fill_cat_cols].fillna('NA')
        X[self.fill_num_cols] = X[self.fill_num_cols].fillna(0)

        return X