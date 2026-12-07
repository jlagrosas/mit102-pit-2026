"""
Author: Jessie Christopher Elagrosas
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.metrics import confusion_matrix
import pandas as pd
from sklearn.base import clone

from .base_classifier import BaseClassifier


class KNNClassifier(BaseClassifier):

    def __init__(self, k=5):

        self.k = k
        self.results = None
        self.fold_results = None
        self.confusion_matrix = None
        self.class_labels = ["Low", "Moderate", "High"]

        super().__init__("KNN")
        


    # implement the abstract method from BaseClassifier    
    def build_model(self):
    
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=self.k
            ))
        ])

    
    
    def evaluate(self, X, y, n_splits=10):
        """
        Evaluate KNN using stratified cross-validation.

        Calculates evaluation metrics for each fold
        and overall out-of-fold predictions.

        Returns:
            dict: Overall evaluation results.
        """

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        self.fold_results = []

        all_y_true = []
        all_y_pred = []

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(X, y), start=1
        ):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            # Create a fresh model for each fold
            model = clone(self.model)

            # Train
            model.fit(X_train, y_train)

            # Predict
            y_pred = model.predict(X_test)

            # Store predictions
            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)

            # Calculate confusion matrix for this fold
            cm = confusion_matrix(
                y_test,
                y_pred,
                labels=self.class_labels
            )

            # Calculate specificity per class
            specificities = []

            for i in range(len(cm)):

                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                tn = cm.sum() - (tp + fp + fn)

                specificity = (
                    tn / (tn + fp)
                    if (tn + fp) > 0 else 0
                )

                specificities.append(specificity)

            # Calculate fold metrics
            accuracy = accuracy_score(y_test, y_pred)

            precision = precision_score(
                y_test, y_pred,
                average="macro",
                zero_division=0
            )

            recall = recall_score(
                y_test, y_pred,
                average="macro",
                zero_division=0
            )

            sensitivity = recall

            specificity = sum(specificities) / len(specificities)

            f1 = f1_score(
                y_test, y_pred,
                average="macro",
                zero_division=0
            )

            # Store fold results
            self.fold_results.append({
                "fold": fold,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "sensitivity": sensitivity,
                "f1_score": f1
            })

        # Calculate overall confusion matrix
        self.confusion_matrix = confusion_matrix(
            all_y_true,
            all_y_pred,
            labels=self.class_labels
        )

        # Calculate overall evaluation metrics
        cm = self.confusion_matrix

        specificities = []

        for i in range(len(cm)):

            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - (tp + fp + fn)

            specificities.append(
                tn / (tn + fp) if (tn + fp) > 0 else 0
            )

        self.results = {
            "accuracy": accuracy_score(all_y_true, all_y_pred),

            "precision": precision_score(
                all_y_true, all_y_pred,
                average="macro",
                zero_division=0
            ),

            "recall": recall_score(
                all_y_true, all_y_pred,
                average="macro",
                zero_division=0
            ),

            "specificity": sum(specificities) / len(specificities),

            "sensitivity": recall_score(
                all_y_true, all_y_pred,
                average="macro",
                zero_division=0
            ),

            "f1_score": f1_score(
                all_y_true, all_y_pred,
                average="macro",
                zero_division=0
            )
        }

        return self.results


    
    def get_results(self):
        """
        Return the evaluation results.

        Returns:
            dict: Evaluation metrics.
        """

        return self.results


    def get_confusion_matrix(self):
        """
        Return the confusion matrix as a labeled DataFrame.

        Returns:
            DataFrame: Confusion matrix.
        """

        if self.confusion_matrix is None:
            raise ValueError(
                "Confusion matrix not available. Run evaluate() first."
            )

        labels = self.class_labels

        return pd.DataFrame(
            self.confusion_matrix,
            index=[f"Actual {label}" for label in labels],
            columns=[f"Predicted {label}" for label in labels]
        )



    def display_results_per_fold(self):
        """
        Display evaluation results for each fold.

        Also displays the mean and standard deviation
        of the evaluation metrics.
        """

        if self.fold_results is None:
            raise ValueError(
                "Fold results not available. Run evaluate() first."
            )

        df = pd.DataFrame(self.fold_results)

        # Format percentage values
        metrics = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "sensitivity",
            "f1_score"
        ]

        display_df = df.copy()

        display_df[metrics] = display_df[metrics] * 100

        print("=" * 70)

        print(
            display_df.to_string(
                index=False,
                formatters={
                    metric: "{:.2f}%".format
                    for metric in metrics
                }
            )
        )

        # Calculate mean and standard deviation
        summary = df[metrics].agg(["mean", "std"]).T * 100
        summary.columns = ["Mean (%)", "Std. Dev. (%)"]

        print("\nSUMMARY: MEAN AND STANDARD DEVIATION")
        print("=" * 50)

        print(summary.round(2).to_string())

        return df