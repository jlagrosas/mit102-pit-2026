import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from classifiers.knn_classifier import KNNClassifier
from classifiers.logistic_regression_classifier import LogisticRegressionClassifier
from classifiers.naive_bayes_classifier import NaiveBayesClassifier
from classifiers.random_forest_classifier import RandomForestClassifier
from classifiers.svm_classifier import SVMClassifier
from data.data_preparation import DataPreparation
from evaluation.classification_evaluator import ClassificationEvaluator
from evaluation.evaluation_reporter import EvaluationReporter
from visualizers.results_visualizer import ResultsVisualizer


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR.parent / "data" / "raw" / "earthquake_dataset.csv"

CLASS_LABELS = ["Low", "Moderate", "High"]
N_SPLITS = 10

# controls the randomness involved in constructing the decision trees
RANDOM_STATE = 42

# for knn, K_VALUE is the number of nearest neihbors
K_VALUE = 5


# N_ESTIMATORS is the number of decision trees to build
N_ESTIMATORS = 100

# C_VALUE controls the strength (logistic regression)
C_VALUE = 1.0

MAX_ITER = 1000
SVM_C = 1.0
SVM_KERNEL = "rbf"
SVM_GAMMA = "scale"


def main():
    parser = argparse.ArgumentParser(
        description="Earthquake Impact Classification System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Commands:\n"
            "  run         Show detailed reports for all classifiers and a comparison chart.\n"
            "  basic_info  Show dataset information and impact score boundaries.\n"
            "  cm_all      Show each classifier's confusion matrix.\n"
            "  summary     Show the overall comparison and chart."
        ),
    )
    parser.add_argument("command", choices=("run", "basic_info", "cm_all", "summary"))
    command = parser.parse_args().command


    # Load the dataset (earthquake CSV)
    data_preparation = DataPreparation(DATASET_PATH)

    if command == "basic_info":
        data_preparation.prepare_data()
        return

    # prepare_data() also prints the dataset information used by basic_info.
    with redirect_stdout(StringIO()):
        X, y = data_preparation.prepare_data()

    classifiers = (
        KNNClassifier(k=K_VALUE),
        RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=RANDOM_STATE,
        ),
        LogisticRegressionClassifier(
            C=C_VALUE,
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
        ),
        NaiveBayesClassifier(var_smoothing=1e-9),
        SVMClassifier(
            C=SVM_C,
            kernel=SVM_KERNEL,
            gamma=SVM_GAMMA,
            random_state=RANDOM_STATE,
        ),
    )

    if command == "run":
        print(f"Classifier Evaluation ({N_SPLITS}-Fold Cross-Validation)")
    elif command == "cm_all":
        print(f"Confusion Matrices ({N_SPLITS}-Fold Cross-Validation)")

    overall_results = {}

    for classifier in classifiers:
        model_name = classifier.get_name()
        evaluator = ClassificationEvaluator(
            model=classifier.build_model(),
            model_name=model_name,
            class_labels=CLASS_LABELS,
            n_splits=N_SPLITS,
            random_state=RANDOM_STATE,
        )
        evaluator.evaluate(X, y)

        if command == "run":
            reporter = EvaluationReporter(evaluator)
            reporter.display_results_per_fold()
            reporter.display_summary()
            reporter.display_confusion_matrix()
            reporter.display_classification_results()
        elif command == "cm_all":
            EvaluationReporter(evaluator).display_confusion_matrix()

        if command in ("run", "summary"):
            overall_results[model_name] = evaluator.get_summary()["mean"].to_dict()

    # The visualizer prints the overall comparison and opens the chart.
    if command in ("run", "summary"):
        ResultsVisualizer().display_overall_result(overall_results)


if __name__ == "__main__":
    main()
