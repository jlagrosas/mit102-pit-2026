from pathlib import Path
import pandas as pd


class EvaluationReporter:
    """
    Present and export the results produced by ClassificationEvaluator.

    This class does not train models or calculate evaluation metrics.
    It only formats and exports results already stored by the evaluator.
    """

    def __init__(self, evaluator):
        
        self.evaluator = evaluator
        self.model_name = evaluator.get_model_name().upper()

    # DISPLAY methods
    def display_results_per_fold(self):
        """
        Display evaluation metrics for every cross-validation fold.
        """

        df = self.evaluator.get_fold_results().copy()

        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "sensitivity",
            "f1_score"
        ]

        display_df = df.copy()
        display_df[metric_columns] = (
            display_df[metric_columns] * 100
        )

        formatters = {
            metric: "{:.2f}%".format
            for metric in metric_columns
        }

        print("\nEVALUATION RESULTS PER FOLD: ",  self.evaluator.get_model_name())
        print("=" * 70)
        print(
            display_df.to_string(
                index=False,
                formatters=formatters
            )
        )

        return df

    def display_summary(self):
        """
        Display the mean and standard deviation across folds.
        """

        summary = self.evaluator.get_summary().copy() * 100

        summary.columns = [
            "Mean (%)",
            "Std. Dev. (%)"
        ]

        print("\nSUMMARY: MEAN AND STANDARD DEVIATION")
        print("=" * 55)
        print(summary.round(2).to_string())

        return summary

    
    
    def display_confusion_matrix(self):
        """
        Display the combined out-of-fold confusion matrix.
        """

        cm = self.evaluator.get_confusion_matrix()

        print("\nCONFUSION MATRIX: ",  self.evaluator.get_model_name())
        print("=" * 70)
        print(cm.to_string())

        return cm

    # EXPORT METHOD
    def export_results(self, output_dir="reports", filename="evaluation"):
        """
        Export evaluation results to three CSV files.

        Files:
            <filename>_fold_results.csv
            <filename>_summary.csv
            <filename>_confusion_matrix.csv

        Returns:
            dict: Paths of the generated CSV files.
        """

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        fold_results = self.evaluator.get_fold_results()
        summary = self.evaluator.get_summary()
        confusion_matrix = self.evaluator.get_confusion_matrix()

        files = {
            "fold_results": output_path / f"{filename}_fold_results.csv",
            "summary": output_path / f"{filename}_summary.csv",
            "confusion_matrix": output_path / f"{filename}_confusion_matrix.csv"
        }

        fold_results.to_csv(
            files["fold_results"],
            index=False
        )

        summary.to_csv(
            files["summary"],
            index=True
        )

        confusion_matrix.to_csv(
            files["confusion_matrix"],
            index=True
        )

        
        
        print("\nEVALUATION RESULTS EXPORTED")
        print("=" * 55)

        for report_type, file_path in files.items():
            print(f"{report_type}: {file_path}")

        return files


    def display_classification_results(self):
        """
        Display the overall classification results using mean metrics.
        """

        summary = self.evaluator.get_summary()

        metrics = {
            "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "Specificity": "specificity",
        "Sensitivity": "sensitivity",
        "F1-Score": "f1_score"
        }

        print("\n" + "=" * 65)
        print(f"{self.model_name} CLASSIFICATION RESULTS")
        print("=" * 65)

        print(
            f"{'Evaluation Metric':<30}"
            f"{'Value':>12}"
            f"{'Percentage':>18}"
        )

        print("-" * 65)

        for display_name, metric_name in metrics.items():

            value = summary.loc[metric_name, "mean"]

            print(
                f"{display_name:<30}"
                f"{value:>12.4f}"
                f"{value * 100:>17.2f}%"
            )

        print("=" * 65)