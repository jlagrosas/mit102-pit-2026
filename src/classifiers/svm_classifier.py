from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from .base_classifier import BaseClassifier


class SVMClassifier(BaseClassifier):
    """Support Vector Machine model configuration and prediction interface.

    Cross-validation, evaluation metrics, confusion matrices, and reporting
    are handled by ClassificationEvaluator and EvaluationReporter.
    """

    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        gamma="scale",
        random_state=42
    ):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.random_state = random_state

        super().__init__("Support Vector Machine")


    def build_model(self):
        """
        Return a fresh, unfitted SVM pipeline.

        StandardScaler is included in the pipeline so scaling is fitted
        independently within each cross-validation training fold.
        """
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                C=self.C,
                kernel=self.kernel,
                gamma=self.gamma,
                random_state=self.random_state
            ))
        ])



    def train(self, X, y):
        """
        Fit the SVM pipeline using the supplied training data.
        """
        self.model.fit(X, y)
        self._is_trained = True



    def predict(self, X):
        """
        Predict class labels for the supplied feature data.
        """
        
        if not self._is_trained:
            raise ValueError("The model has not been trained. Call train() first.")

        return self.model.predict(X)
