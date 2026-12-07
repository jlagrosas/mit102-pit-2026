"""
Author: Jessie Christopher Elagrosas
"""
from abc import ABC, abstractmethod


class BaseClassifier(ABC):
    """
    Abstract base class for all classification algorithms.

    All classifier implementations must inherit from this class 
    and implement the build_model() method.
    """

    def __init__(self, name):
        """
        Initialize the classifier.

        Args:
            name (str): Name of the classification algorithm.
        """
        
        self.name = name
        self._is_trained = False
        self.model = self.build_model()

    
    @abstractmethod
    def build_model(self):
        """
        Build and return the Scikit-learn classification model.

        Abstract method, must be implemented by the subclasses.
        """
        pass

    # @abstractmethod
    # def get_confusion_matrix(self):
    #     """
    #     Return the confusion matrix.
    #     """
    #     pass
    
    def get_model(self):
        """
        Return the underlying model. (Scikit-learn model)

        Returns:
            sklearn estimator: Classification model.
        """
        return self.model

    
    def get_name(self):
        """
        Return the classifier name.

        Returns:
            str: Name of the classifier.
        """
        return self.name

    
    def train(self, X, y):
        """
        Train the classification model using training data.

        Args:
            X: Training features.
            y: Training target.

        Returns:
            BaseClassifier: Current classifier instance.
        """
        self.model.fit(X, y)
        return self

    
    def predict(self, X):
        """
        Generate predictions using the trained model.

        Args:
            X: Input features.

        Returns:
            array: Predicted class labels.
        """
        return self.model.predict(X)

    
    def __str__(self):
        return f"{self.name} Classifier"
