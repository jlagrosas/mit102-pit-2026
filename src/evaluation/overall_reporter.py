from pathlib import Path
import pandas as pd


class OverallReporter:
    """
    Present and export results produced by ClassificationEvaluator.

    This class does not train models or calculate evaluation metrics.
    It formats and exports results already stored by the evaluator.
    """

    METRIC_LABELS = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "specificity": "Specificity",
        "sensitivity": "Sensitivity",
        "f1_score": "F1-Score",
    }


    def __init__(self, evaluator):
        self.evaluator = evaluator



    # Individual classifier reports
    def display_classification_results(self):
        """
        Display the mean metrics for this classifier.
        """
        
        summary = self.evaluator.get_summary()
        values = self._extract_mean_metrics(summary)

        print("\n" + "=" * 75)
        print(f"{self.evaluator.get_model_name().upper()} CLASSIFICATION RESULTS")
        print("=" * 75)
        print(
            f"{'Evaluation Metric':<25}"
            f"{'Value':>12}"
            f"{'Percentage':>16}"
        )
        print("-" * 55)

        for metric, label in self.METRIC_LABELS.items():
            value = values[metric]
            print(f"{label:<25}{value:>12.4f}{value * 100:>15.2f}%")

        print("=" * 55)
        
        return values

    
    
    def display_results_per_fold(self):
        """
        Display evaluation metrics for every cross-validation fold.
        """
        
        df = self.evaluator.get_fold_results().copy()

        metric_columns = list(self.METRIC_LABELS)
        display_df = df.copy()
        display_df[metric_columns] *= 100

        formatters = {
            metric: "{:.2f}%".format
            for metric in metric_columns
        }

        print("\nEVALUATION RESULTS PER FOLD")
        print("=" * 105)
        print(display_df.to_string(index=False, formatters=formatters))
        
        return df

    
    
    def display_summary(self):
        """
        Display the mean and standard deviation across folds.
        """
        
        summary = self.evaluator.get_summary().copy() * 100
        summary.columns = ["Mean (%)", "Std. Dev. (%)"]

        print("\nSUMMARY: MEAN AND STANDARD DEVIATION")
        print("=" * 55)
        print(summary.round(2).to_string())
        
        return summary

    
    
    def display_confusion_matrix(self):
        """
        Display the combined out-of-fold confusion matrix.
        """
        
        cm = self.evaluator.get_confusion_matrix()

        print("\nCOMBINED OUT-OF-FOLD CONFUSION MATRIX")
        print("=" * 55)
        print(cm.to_string())
        
        return cm

    
    
    # ==========================================
    # OVERALL COMPARISON REPORT
    # ==========================================

    @classmethod
    def display_overall_classification_results(cls, evaluators):
        """
        Display comparative metrics, F1-score ranking, and best classifiers.

        Args:
            evaluators (dict):
                Mapping of display names to completed ClassificationEvaluator
                instances. Each evaluator must have completed evaluate().
        """
        
        if not evaluators:
            raise ValueError("No classifier evaluators were provided.")

        rows = []
        
        for classifier_name, evaluator in evaluators.items():
            summary = evaluator.get_summary()
            metrics = cls._extract_mean_metrics(summary)
            rows.append({
                "Classifier": classifier_name,
                **metrics,
            })

        results = pd.DataFrame(rows).set_index("Classifier")

        # Sort descending by macro F1-score for the ranking.
        ranking = results.sort_values(
            by="f1_score",
            ascending=False,
            kind="stable"
        )

        print("\n" + "=" * 90)
        print("OVERALL CLASSIFICATION RESULTS")
        print("=" * 90)

        headers = [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("specificity", "Specificity"),
            ("sensitivity", "Sensitivity"),
            ("f1_score", "F1-Score"),
        ]

        name_width = max(32, max(len(name) for name in results.index) + 2)
        header_line = (
            f"{'':<{name_width}}"
            + "".join(f"{label:>12}" for _, label in headers)
        )
        print(header_line)

        for classifier_name, row in results.iterrows():
            line = f"{classifier_name:<{name_width}}"
            line += "".join(
                f"{row[metric] * 100:>11.2f}%"
                for metric, _ in headers
            )
            print(line)

        print("=" * 90)

        print("\nCLASSIFIER PERFORMANCE RANKING")
        print("-" * 65)
        for position, (classifier_name, row) in enumerate(
            ranking.iterrows(), start=1
        ):
            print(
                f"{position}. {classifier_name:<34}"
                f"F1-Score: {row['f1_score'] * 100:.2f}%"
            )
        print("-" * 65)

        highest_accuracy_name = results["accuracy"].idxmax()
        highest_f1_name = results["f1_score"].idxmax()

        print("\nBEST CLASSIFIER SUMMARY")
        print("-" * 65)
        print(
            f"Highest Accuracy : {highest_accuracy_name} "
            f"({results.loc[highest_accuracy_name, 'accuracy'] * 100:.2f}%)"
        )
        print(
            f"Highest F1-Score : {highest_f1_name} "
            f"({results.loc[highest_f1_name, 'f1_score'] * 100:.2f}%)"
        )
        print("-" * 65)

        return results, ranking

    
    
    @staticmethod
    def _extract_mean_metrics(summary):
        """
        Extract the mean of each metric from the evaluator summary.
        """
        if "mean" not in summary.columns:
            raise ValueError(
                "Evaluator summary must contain a 'mean' column."
            )

        required = [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "sensitivity",
            "f1_score",
        ]
        missing = [metric for metric in required if metric not in summary.index]
        
        if missing:
            raise ValueError(
                "Evaluator summary is missing metrics: "
                + ", ".join(missing)
            )

        return {
            metric: float(summary.loc[metric, "mean"])
            for metric in required
        }

    # ==========================================
    # EXPORT METHOD
    # ==========================================

    def export_results(self, output_dir="reports", filename="evaluation"):
        """
        Export fold results, summary, and confusion matrix to CSV.
        """
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        fold_results = self.evaluator.get_fold_results()
        summary = self.evaluator.get_summary()
        confusion_matrix = self.evaluator.get_confusion_matrix()

        files = {
            "fold_results": output_path / f"{filename}_fold_results.csv",
            "summary": output_path / f"{filename}_summary.csv",
            "confusion_matrix": output_path / f"{filename}_confusion_matrix.csv",
        }

        fold_results.to_csv(files["fold_results"], index=False)
        summary.to_csv(files["summary"], index=True)
        confusion_matrix.to_csv(files["confusion_matrix"], index=True)

        print("\nEVALUATION RESULTS EXPORTED")
        print("=" * 55)
        for report_type, file_path in files.items():
            print(f"{report_type}: {file_path}")

        return files
