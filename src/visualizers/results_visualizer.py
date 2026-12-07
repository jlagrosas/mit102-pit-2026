
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class ResultsVisualizer:

    METRICS = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "Specificity": "specificity",
        "Sensitivity": "sensitivity",
        "F1-Score": "f1_score"
    }

    def display_results(self, classifier_name, results):

        print("\n" + "=" * 65)
        print(f"{classifier_name.upper()} CLASSIFICATION RESULTS")
        print("=" * 65)

        print(
            f"{'Evaluation Metric':<25}"
            f"{'Value':>15}"
            f"{'Percentage':>20}"
        )

        print("-" * 65)

        for label, key in self.METRICS.items():

            value = float(results[key])

            print(
                f"{label:<25}"
                f"{value:>15.4f}"
                f"{value * 100:>19.2f}%"
            )

        print("=" * 65)

    def display_overall_result(self, all_results):

        if not all_results:
            print("No classification results available.")
            return

        # Convert results into a DataFrame
        df = pd.DataFrame(all_results).T

        metric_keys = list(self.METRICS.values())

        # Validate required metrics
        missing_metrics = [
            metric for metric in metric_keys
            if metric not in df.columns
        ]

        if missing_metrics:
            raise ValueError(
                f"Missing evaluation metrics: {missing_metrics}"
            )

        df = df[metric_keys].astype(float)

        # ==========================================
        # 1. OVERALL SUMMARY
        # ==========================================

        print("\n\n")
        print("=" * 90)
        print("OVERALL CLASSIFICATION RESULTS")
        print("=" * 90)

        display_df = df.rename(
            columns={
                key: label
                for label, key in self.METRICS.items()
            }
        ) * 100

        print(
            display_df.to_string(
                float_format=lambda value: f"{value:.2f}%"
            )
        )

        print("=" * 90)

        # ==========================================
        # 2. PERFORMANCE RANKING
        # ==========================================

        ranking = df.sort_values(
            by="f1_score",
            ascending=False
        )

        print("\nCLASSIFIER PERFORMANCE RANKING")
        print("-" * 65)

        for rank, (name, row) in enumerate(
            ranking.iterrows(),
            start=1
        ):

            print(
                f"{rank}. {name:<35}"
                f"F1-Score: {row['f1_score'] * 100:.2f}%"
            )

        print("-" * 65)

        # ==========================================
        # 3. BEST CLASSIFIER
        # ==========================================

        best_accuracy = df["accuracy"].idxmax()
        best_f1 = df["f1_score"].idxmax()

        print("\nBEST CLASSIFIER SUMMARY")
        print("-" * 65)

        print(
            f"Highest Accuracy : {best_accuracy} "
            f"({df.loc[best_accuracy, 'accuracy'] * 100:.2f}%)"
        )

        print(
            f"Highest F1-Score : {best_f1} "
            f"({df.loc[best_f1, 'f1_score'] * 100:.2f}%)"
        )

        print("-" * 65)

        # ==========================================
        # 4. GROUPED BAR CHART
        # ==========================================

        chart_df = df.rename(
            columns={
                key: label
                for label, key in self.METRICS.items()
            }
        ) * 100

        ax = chart_df.plot(
            kind="bar",
            figsize=(13, 7),
            width=0.8,
            color=[
                "#4deeea",  # Accuracy
                "#ffe700",  # Precision
                "#f39c12",  # Recall
                "#479f78",  # Specificity
                "#e74c3c",  # Sensitivity
                "#74ee15"   # F1-Score
            ]
        )

        ax.set_title(
            "Classification Performance Comparison",
            fontsize=15,
            fontweight="bold"
        )

        ax.set_xlabel("Classification Algorithm")
        ax.set_ylabel("Performance (%)")

        ax.set_ylim(0, 105)

        ax.legend(
            title="Evaluation Metrics",
            bbox_to_anchor=(1.02, 1),
            loc="upper left"
        )

        ax.tick_params(axis="x", rotation=20)

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.5
        )

        plt.tight_layout()
        plt.show()

        # ==========================================
        # 5. PERFORMANCE HEATMAP
        # ==========================================

        # fig, ax = plt.subplots(figsize=(12, 6))

        # image = ax.imshow(
        #     chart_df.values,
        #     aspect="auto",
        #     vmin=0,
        #     vmax=100
        # )

        # ax.set_title(
        #     "Classification Performance Heatmap",
        #     fontsize=15,
        #     fontweight="bold"
        # )

        # ax.set_xticks(range(len(chart_df.columns)))
        # ax.set_xticklabels(
        #     chart_df.columns,
        #     rotation=30,
        #     ha="right"
        # )

        # ax.set_yticks(range(len(chart_df.index)))
        # ax.set_yticklabels(chart_df.index)

        # # Display metric values inside cells
        # for i in range(len(chart_df.index)):
        #     for j in range(len(chart_df.columns)):

        #         value = chart_df.iloc[i, j]

        #         ax.text(
        #             j,
        #             i,
        #             f"{value:.2f}%",
        #             ha="center",
        #             va="center"
        #         )

        # fig.colorbar(
        #     image,
        #     ax=ax,
        #     label="Performance (%)"
        # )

        # plt.tight_layout()
        # plt.show()
