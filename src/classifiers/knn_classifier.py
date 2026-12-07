from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from classifiers.base_classifier import BaseClassifier


class KNNClassifier(BaseClassifier):

    def __init__(self, k=5):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")

        self._k = k

        super().__init__("K-Nearest Neighbors")


    def build_model(self):
        """Create and return a KNN pipeline."""

        return Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=self._k))
        ])


    def train(self, X, y):
        self._validate_training_data(X, y)
        self.model.fit(X, y)
        self._is_trained = True


    def predict(self, X):
        self._validate_prediction_data(X)
        return self.model.predict(X)