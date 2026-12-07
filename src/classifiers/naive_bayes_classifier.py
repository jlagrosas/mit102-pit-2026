from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import pandas as pd

from .base_classifier import BaseClassifier


class NaiveBayesClassifier(BaseClassifier):

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.results = None
        self.fold_results = None
        self.confusion_matrix = None
        self.class_labels = ["Low", "Moderate", "High"]

        super().__init__("Naive Bayes")

    # Implement the abstract method from BaseClassifier.
    def build_model(self):
        return GaussianNB(
            var_smoothing=self.var_smoothing
        )

    def evaluate(self, X, y, n_splits=10):
        """Evaluate Naive Bayes using stratified k-fold cross-validation.

        Stores metrics for every fold and creates a combined confusion
        matrix from all out-of-fold predictions.

        Returns:
            dict: Mean evaluation metrics across all folds.
        """
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        self.fold_results = []
        all_y_true = []
        all_y_pred = []

        for fold_number, (train_idx, test_idx) in enumerate(
            cv.split(X, y), start=1
        ):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            # Train a fresh model for this fold.
            model = clone(self.model)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            all_y_true.extend(y_test.tolist())
            all_y_pred.extend(y_pred.tolist())

            # Fold-level confusion matrix for one-vs-rest specificity.
            cm = confusion_matrix(
                y_test,
                y_pred,
                labels=self.class_labels
            )

            specificities = []
            for i in range(len(cm)):
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                tn = cm.sum() - tp - fp - fn

                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                specificities.append(specificity)

            fold_metrics = {
                "fold": fold_number,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(
                    y_test, y_pred,
                    average="macro",
                    zero_division=0
                ),
                "recall": recall_score(
                    y_test, y_pred,
                    average="macro",
                    zero_division=0
                ),
                "specificity": sum(specificities) / len(specificities),
                "sensitivity": recall_score(
                    y_test, y_pred,
                    average="macro",
                    zero_division=0
                ),
                "f1_score": f1_score(
                    y_test, y_pred,
                    average="macro",
                    zero_division=0
                )
            }

            self.fold_results.append(fold_metrics)

        # Combined out-of-fold confusion matrix: every observation is
        # represented exactly once.
        self.confusion_matrix = confusion_matrix(
            all_y_true,
            all_y_pred,
            labels=self.class_labels
        )

        # Mean of the per-fold metrics (excluding the fold number).
        fold_df = pd.DataFrame(self.fold_results)
        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "sensitivity",
            "f1_score"
        ]
        self.results = fold_df[metric_columns].mean().to_dict()

        return self.results

    

    def get_fold_results(self):
        """Return the per-fold metrics as a DataFrame."""
        if self.fold_results is None:
            raise ValueError(
                "Fold results not available. Run evaluate() first."
            )
        return pd.DataFrame(self.fold_results)

    def get_results(self):
        """Return the mean evaluation metrics across folds."""
        return self.results

    def get_confusion_matrix(self):
        """Return the combined out-of-fold confusion matrix as a DataFrame."""
        if self.confusion_matrix is None:
            raise ValueError(
                "Confusion matrix not available. Run evaluate() first."
            )

        return pd.DataFrame(
            self.confusion_matrix,
            index=[f"Actual {label}" for label in self.class_labels],
            columns=[f"Predicted {label}" for label in self.class_labels]
            
        )


    def display_results_per_fold(self):
        """Print each fold's metrics and the mean and standard deviation."""
        if self.fold_results is None:
            raise ValueError(
                "Fold results not available. Run evaluate() first."
            )

        df = pd.DataFrame(self.fold_results)
        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "sensitivity",
            "f1_score"
        ]

        # Convert metrics to percentages for display only.
        display_df = df.copy()
        display_df[metric_columns] = display_df[metric_columns] * 100

        print("=" * 70)
        print("NAIVE BAYES - EVALUATION RESULTS PER FOLD")
        print("=" * 70)

        formatters = {
            metric: "{:.2f}%".format
            for metric in metric_columns
        }
        print(display_df.to_string(index=False, formatters=formatters))

        summary = df[metric_columns].agg(["mean", "std"]).T * 100
        summary.columns = ["Mean (%)", "Std. Dev. (%)"]

        print("\nSUMMARY: MEAN AND STANDARD DEVIATION")
        print("=" * 50)
        print(summary.round(2).to_string())

        return df
