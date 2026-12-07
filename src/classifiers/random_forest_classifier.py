from sklearn.ensemble import RandomForestClassifier as SKRandomForestClassifier

from .base_classifier import BaseClassifier


class RandomForestClassifier(BaseClassifier):
    """
    Random Forest model configuration and prediction interface.

    Cross-validation, evaluation metrics, confusion matrices, and reporting
    are handled by ClassificationEvaluator and EvaluationReporter.

    https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
    """

    def __init__(self, n_estimators=100, random_state=42):
        if (
            not isinstance(n_estimators, int)
            or isinstance(n_estimators, bool)
            or n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer.")

        self.n_estimators = n_estimators
        self.random_state = random_state

        super().__init__("Random Forest")

    
    
    def build_model(self):
        """
        Return a new, unfitted scikit-learn Random Forest estimator.
        
        
        """
        return SKRandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state
        )

    def train(self, X, y):
        """
        Fit the Random Forest model using the supplied training data.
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
