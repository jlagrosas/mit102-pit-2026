
from sklearn.ensemble import RandomForestClassifier as SKRandomForestClassifier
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


class RandomForestClassifier(BaseClassifier):

    def __init__(self, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.results = None
        self.fold_results = None
        self.confusion_matrix = None
        self.class_labels = ["Low", "Moderate", "High"]

        super().__init__("Random Forest")



    # implement the abstract method from BaseClassifier
    def build_model(self):
        return SKRandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state
        )



    def evaluate(self, X, y, n_splits=10):

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        self.fold_results = []

        # Collect out-of-fold predictions for the combined confusion matrix.
        all_y_true = []
        all_y_pred = []

        for fold_number, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            # Create a fresh model for each fold.
            model = clone(self.model)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            all_y_true.extend(y_test.tolist())
            all_y_pred.extend(y_pred.tolist())

            # Fold-level confusion matrix for specificity calculation.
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

                specificity = (
                    tn / (tn + fp)
                    if (tn + fp) > 0
                    else 0
                )
                specificities.append(specificity)

            metrics = {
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

            self.fold_results.append(metrics)

        # Combined out-of-fold confusion matrix across all folds.
        self.confusion_matrix = confusion_matrix(
            all_y_true,
            all_y_pred,
            labels=self.class_labels
        )

        # Calculate average metrics across all folds.
        self.results = {
            metric: sum(fold[metric] for fold in self.fold_results) / len(self.fold_results)
            for metric in self.fold_results[0]
        }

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

        return self.results



    def get_confusion_matrix(self):
        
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
        """
        Display evaluation metrics for each fold, together with
        the mean and standard deviation across folds.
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

        # Convert metric values to percentages for display.
        display_df = df.copy()
        display_df[metric_columns] = display_df[metric_columns] * 100

        print("=" * 70)
        formatters = {
            metric: "{:.2f}%".format
            for metric in metric_columns
        }
        print(display_df.to_string(index=False, formatters=formatters))

        # Mean and sample standard deviation across folds.
        summary = df[metric_columns].agg(["mean", "std"]).T * 100
        summary.columns = ["Mean (%)", "Std. Dev. (%)"]

        print("\nSUMMARY: MEAN AND STANDARD DEVIATION")
        print("=" * 50)
        print(summary.round(2).to_string())

        return df