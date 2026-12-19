
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.utils import _safe_indexing


class ClassificationEvaluator:

    def __init__(
        self,
        model,
        model_name,
        class_labels,
        n_splits=10,
        random_state=42
    ):
        """
        Initialize the classification evaluator.

        Parameters:
            model: Scikit-learn estimator or Pipeline.
            class_labels: Ordered list of target class labels.
            n_splits: Number of cross-validation folds.
            random_state: Random seed for reproducibility; the random shuffling of records when constructing the training and testing folds.
        """
        
        self.model_name = model_name
        self.model = model
        self.class_labels = class_labels
        self.n_splits = n_splits
        self.random_state = random_state

        self.fold_results = None
        self.results = None
        self.confusion_matrix = None
        self.summary = None



    # MAIN EVALUATION METHOD    
    def evaluate(self, X, y):
        """
        Perform Stratified K-Fold Cross Validation.

        Returns:
            dict: Mean evaluation metrics across folds.
        """

        self.fold_results = []

        all_y_true = []
        all_y_pred = []

        # https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
        cv = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        for fold_number, (train_idx, test_idx) in enumerate(
            cv.split(X, y),
            start=1
        ):

            X_train = _safe_indexing(X, train_idx)
            X_test = _safe_indexing(X, test_idx)

            y_train = _safe_indexing(y, train_idx)
            y_test = _safe_indexing(y, test_idx)

            # Create a fresh model for each fold.
            model = clone(self.model)

            # Train model.
            model.fit(X_train, y_train)

            # Generate predictions.
            y_pred = model.predict(X_test)

            # Collect out-of-fold predictions.
            all_y_true.extend(np.asarray(y_test).tolist())
            all_y_pred.extend(np.asarray(y_pred).tolist())

            # Calculate metrics for the current fold.
            fold_metrics = self.calculate_metrics(
                y_test,
                y_pred
            )

            fold_metrics["fold"] = fold_number

            self.fold_results.append(fold_metrics)

        # Generate combined out-of-fold confusion matrix.
        self.confusion_matrix = confusion_matrix(
            all_y_true,
            all_y_pred,
            labels=self.class_labels
        )

        # Calculate mean and standard deviation.
        self.calculate_summary()

        return self.results




    # METRIC CALCULATIONS
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate classification metrics for one fold.
        """

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=self.class_labels
        )

        specificity = self.calculate_specificity(cm)

        recall = recall_score(
            y_true,
            y_pred,
            labels=self.class_labels,
            average="macro",
            zero_division=0
        )

        return {
            "accuracy": accuracy_score(y_true, y_pred),

            "precision": precision_score(
                y_true,
                y_pred,
                labels=self.class_labels,
                average="macro",
                zero_division=0
            ),

            "recall": recall,

            "specificity": specificity,

            "sensitivity": recall,

            "f1_score": f1_score(
                y_true,
                y_pred,
                labels=self.class_labels,
                average="macro",
                zero_division=0
            )
        }



    def calculate_specificity(self, cm):
        """
        Calculate macro-average specificity using
        one-vs-rest classification.
        """

        specificities = []

        for i in range(len(cm)):

            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - tp - fp - fn

            specificity = (
                tn / (tn + fp)
                if (tn + fp) > 0
                else 0
            )

            specificities.append(specificity)

        return np.mean(specificities)

    # SUMMARY CALCULATION
    def calculate_summary(self):
        """
        Calculate mean and standard deviation
        across all folds.
        """

        df = pd.DataFrame(self.fold_results)

        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "sensitivity",
            "f1_score"
        ]

        self.summary = df[metric_columns].agg(
            ["mean", "std"]
        ).T

        # Mean values for comparison between classifiers.
        self.results = self.summary["mean"].to_dict()

    
    # RESULT ACCESSORS
    def get_fold_results(self):
        """Return individual fold results."""

        if self.fold_results is None:
            raise ValueError("Run evaluate() first.")

        return pd.DataFrame(self.fold_results)

    
    
    def get_overall_results(self):
        """Return mean evaluation metrics across folds."""

        if self.results is None:
            raise ValueError("Run evaluate() first.")

        return self.results

    
    
    def get_summary(self):
        """Return mean and standard deviation."""

        if self.summary is None:
            raise ValueError("Run evaluate() first.")

        return self.summary.copy()

    
    
    def get_confusion_matrix(self):
        """Return the combined out-of-fold confusion matrix."""

        if self.confusion_matrix is None:
            raise ValueError("Run evaluate() first.")

        return pd.DataFrame(
            self.confusion_matrix,
            index=[
                f"Actual {label}"
                for label in self.class_labels
            ],
            columns=[
                f"Predicted {label}"
                for label in self.class_labels
            ]
        )

    def get_model_name(self):

        return self.model_name
