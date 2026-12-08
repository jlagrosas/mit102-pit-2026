from sklearn.naive_bayes import GaussianNB

from .base_classifier import BaseClassifier


class NaiveBayesClassifier(BaseClassifier):
    """
    Naive Bayes classifier using scikit-learn's GaussianNB.

    https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.GaussianNB.html
    """

    def __init__(self, var_smoothing=1e-9):
        
        if not isinstance(var_smoothing, (int, float)) or isinstance(var_smoothing, bool):
            raise TypeError("var_smoothing must be a numeric value.")

        if var_smoothing <= 0:
            raise ValueError("var_smoothing must be greater than 0.")

        self._var_smoothing = float(var_smoothing)
        super().__init__("Naive Bayes")



    def build_model(self):
        """
        Create and return a fresh, unfitted GaussianNB estimator.
        """
        
        return GaussianNB(var_smoothing=self._var_smoothing)



    def train(self, X, y):
        """
        Fit the Naive Bayes model using the supplied training data.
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


    @property
    def var_smoothing(self):
        return self._var_smoothing
