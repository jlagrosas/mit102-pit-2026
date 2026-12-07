from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base_classifier import BaseClassifier


class LogisticRegressionClassifier(BaseClassifier):
    """
    Logistic Regression classifier with standardized input features.

    Cross-validation, metric calculation, and confusion-matrix generation
    are delegated to ClassificationEvaluator.
    """

    def __init__(self, C=1.0, max_iter=1000, random_state=42):

        if C <= 0:
            raise ValueError("C must be greater than zero.")

        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")

        # Set configuration before super().__init__ because the base class
        # initializes self.model by calling the overridden build_model().
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

        super().__init__("Logistic Regression")



    def build_model(self):
        """
        Create and return a fresh, unfitted Logistic Regression pipeline.
        """
        
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                penalty="l2",
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.random_state
            ))
        ])



    def train(self, X, y):
        """
        Fit the classifier using the supplied training data.
        """
        
        self._validate_training_data(X, y)
        self.model.fit(X, y)
        self._is_trained = True



    def predict(self, X):
        """
        Predict class labels for the supplied feature data.
        """
        
        self._validate_prediction_data(X)
        return self.model.predict(X)
