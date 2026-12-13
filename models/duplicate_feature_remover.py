import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class DuplicateFeatureRemover(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X)
        self.n_features_in_ = X.shape[1]
        self.keep_indices_ = []

        for index in range(X.shape[1]):
            is_duplicate = any(
                np.array_equal(X[:, index], X[:, retained])
                for retained in self.keep_indices_
            )
            if not is_duplicate:
                self.keep_indices_.append(index)

        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_indices_]

    def get_support(self):
        support = np.zeros(self.n_features_in_, dtype=bool)
        support[self.keep_indices_] = True
        return support
