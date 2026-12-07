from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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


class LogisticRegressionClassifier(BaseClassifier):

    def __init__(
        self,
        C=1.0,
        max_iter=1000,
        random_state=42
    ):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

        self.results = None
        self.fold_results = None
        self.confusion_matrix = None
        self.class_labels = ["Low", "Moderate", "High"]

        super().__init__("Regularized Logistic Regression")

    # Implement the abstract method from BaseClassifier
    def build_model(self):

        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                penalty="l2",
                C=self.C,
                max_iter=self.max_iter,
                random_state=self.random_state
            ))
        ])

    def evaluate(self, X, y, n_splits=10):
        """
        Evaluate Logistic Regression using stratified cross-validation.

        Calculates evaluation metrics for each fold and overall
        out-of-fold metrics.

        Returns:
            dict: Mean evaluation metrics across all folds.
        """

        all_y_true = []
        all_y_pred = []
        self.fold_results = []

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        for fold_number, (train_idx, test_idx) in enumerate(
            cv.split(X, y), start=1
        ):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            # Create a fresh model for each fold
            model = clone(self.model)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Collect actual and predicted values for the
            # combined out-of-fold confusion matrix
            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)

            # Calculate the confusion matrix for this fold
            cm = confusion_matrix(
                y_test,
                y_pred,
                labels=self.class_labels
            )

            # Calculate specificity for each class (one-vs-rest)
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

            # Calculate evaluation metrics for this fold
            fold_metrics = {
                "fold": fold_number,

                "accuracy": accuracy_score(y_test, y_pred),

                "precision": precision_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),

                "recall": recall_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),

                "specificity": sum(specificities) / len(specificities),

                "sensitivity": recall_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                ),

                "f1_score": f1_score(
                    y_test,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            }

            self.fold_results.append(fold_metrics)

        # Generate combined confusion matrix from all out-of-fold predictions
        self.confusion_matrix = confusion_matrix(
            all_y_true,
            all_y_pred,
            labels=self.class_labels
        )

        # Calculate the mean of each metric across the folds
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
        """
        Return the per-fold evaluation results as a DataFrame.
        """

        if self.fold_results is None:
            raise ValueError(
                "Fold results not available. Run evaluate() first."
            )

        return pd.DataFrame(self.fold_results)

    def get_results(self):
        """Return the mean evaluation metrics across folds."""
        return self.results

    def get_confusion_matrix(self):
        """
        Return the combined out-of-fold confusion matrix as a DataFrame.
        """

        if self.confusion_matrix is None:
            raise ValueError(
                "Confusion matrix not available. Run evaluate() first."
            )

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


    def display_results_per_fold(self):
        """
        Display evaluation metrics for each fold, together with
        the mean and standard deviation across folds.

        Returns:
            DataFrame: Per-fold evaluation results.
        """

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

        # Display metric values as percentages
        display_df = df.copy()
        display_df[metric_columns] = display_df[metric_columns] * 100


        print("=" * 70)

        print(
            display_df.to_string(
                index=False,
                formatters={
                    metric: "{:.2f}%".format
                    for metric in metric_columns
                }
            )
        )

        # Calculate mean and sample standard deviation
        summary = df[metric_columns].agg(["mean", "std"]).T * 100
        summary.columns = ["Mean (%)", "Std. Dev. (%)"]

        print("\nSUMMARY: MEAN AND STANDARD DEVIATION")
        print("=" * 50)

        print(summary.round(2).to_string())

        return df
