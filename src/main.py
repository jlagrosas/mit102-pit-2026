from pathlib import Path
import argparse

from classifiers.knn_classifier import KNNClassifier
from classifiers.random_forest_classifier import RandomForestClassifier
from classifiers.logistic_regression_classifier import LogisticRegressionClassifier
from classifiers.naive_bayes_classifier import NaiveBayesClassifier
from classifiers.svm_classifier import SVMClassifier
from data.data_preparation import DataPreparation

from evaluation.classification_evaluator import ClassificationEvaluator

from evaluation.evaluation_reporter import EvaluationReporter
from evaluation.overall_reporter import OverallReporter
from visualizers.results_visualizer import ResultsVisualizer


# Configuration
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR.parent / "data" / "raw" / "earthquake_dataset.csv"

## TODO: explain
K_VALUE = 5
N_ESTIMATORS = 100
N_SPLITS = 10

## TODO: explain
C_VALUE = 1.0
MAX_ITER = 1000

## TODO: explain
SVM_C = 1.0
SVM_KERNEL = "rbf"
SVM_GAMMA = "scale"

def main():

    # Getting input from args
    parser = argparse.ArgumentParser(
        description="Earthquake Impact Classification System",
        epilog="""
            Examples:
            python main.py run
            python main.py basic_info
            python main.py cm_all
            python main.py summary
        """,
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        "command",
        choices=["run", "basic_info", "cm_all", "summary"],
        help=(
            "'run' executes all classifiers and displays evaluation results;\n"
            "'basic_info' displays dataset information only;\n"
            "'cm_all' displays all confusion matrices;\n"
            "'summary' displays overall classification results and graph only."
        )
    )

    args = parser.parse_args()

    # Load and prepare dataset using the DataPreparation class
    data_preparation = DataPreparation(DATASET_PATH)
    data_preparation.load_dataset()
    
    X, y = data_preparation.prepare_data()

    # Display dataset information only when basic_info is requested.
    if args.command == "basic_info":
        return



    # ==========================================
    # 1. K-NEAREST NEIGHBORS
    # ==========================================

    print("\n\nRunning KNN Classifier...")
    print("Performing 10-Fold Cross Validation...")

    knn = KNNClassifier(k=K_VALUE)  

    knn_evaluator = ClassificationEvaluator(
        model=knn.build_model(),
        model_name=knn.get_name(),
        class_labels=["Low", "Moderate", "High"],
        n_splits=10,
        random_state=42
    )

    knn_evaluator.evaluate(X, y)

    knn_reporter = EvaluationReporter(knn_evaluator)
    if args.command == "run":
        knn_reporter.display_results_per_fold()
        knn_reporter.display_summary()
        knn_reporter.display_confusion_matrix()
        knn_reporter.display_classification_results()
    elif args.command == "cm_all":
        knn_reporter.display_confusion_matrix()


    # # ==========================================
    # # 2. RANDOM FOREST
    # # ==========================================


    print("\n\nRunning Random Forest Classifier...")
    print("Performing 10-Fold Cross Validation...")

    random_forest = RandomForestClassifier(n_estimators=100, random_state=42)

    rf_evaluator = ClassificationEvaluator(
        model=random_forest.build_model(),
        model_name=random_forest.get_name(),
        class_labels=["Low", "Moderate", "High"],
        n_splits=10,
        random_state=42
    )

    rf_evaluator.evaluate(X, y)
    
    rf_reporter = EvaluationReporter(rf_evaluator)
    if args.command == "run":
        rf_reporter.display_results_per_fold()
        rf_reporter.display_summary()
        rf_reporter.display_confusion_matrix()
        rf_reporter.display_classification_results()
    elif args.command == "cm_all":
        rf_reporter.display_confusion_matrix()

    # # ==========================================
    # # 3. REGULARIZED LOGISTIC REGRESSION
    # # ==========================================

    print("\n\nRunning Logistic Regression Classifier...")
    print("Performing 10-Fold Cross Validation...")

    logistic_regression = LogisticRegressionClassifier(
        C=1.0,
        max_iter=1000,
        random_state=42
    )

    lr_evaluator = ClassificationEvaluator(
        model=logistic_regression.build_model(),
        model_name=logistic_regression.get_name(),
        class_labels=["Low", "Moderate", "High"],
        n_splits=10,
        random_state=42
    )

    lr_evaluator.evaluate(X, y)

    lr_reporter = EvaluationReporter(lr_evaluator)
    if args.command == "run":
        lr_reporter.display_results_per_fold()
        lr_reporter.display_summary()
        lr_reporter.display_confusion_matrix()
        lr_reporter.display_classification_results()
    elif args.command == "cm_all":
        lr_reporter.display_confusion_matrix()



    # # ==========================================
    # # 4. NAIVE BAYES
    # # ==========================================

    print("\n\nRunning Naive Bayes Classifier...")
    print("Performing 10-Fold Cross Validation...")

    naive_bayes = NaiveBayesClassifier(var_smoothing=1e-9)

    nb_evaluator = ClassificationEvaluator(
        model=naive_bayes.build_model(),
        model_name=naive_bayes.get_name(),
        class_labels=["Low", "Moderate", "High"],
        n_splits=10,
        random_state=42
    )

    nb_evaluator.evaluate(X, y)

    nb_reporter = EvaluationReporter(nb_evaluator)
    if args.command == "run":
        nb_reporter.display_results_per_fold()
        nb_reporter.display_summary()
        nb_reporter.display_confusion_matrix()
        nb_reporter.display_classification_results()
    elif args.command == "cm_all":
        nb_reporter.display_confusion_matrix()

    # ==========================================
    # 5. SUPPORT VECTOR MACHINE
    # ==========================================

    print("\n\nRunning SVM Classifier...")
    print("Performing 10-Fold Cross Validation...")

    svm = SVMClassifier(
        C=SVM_C,
        kernel=SVM_KERNEL,
        gamma=SVM_GAMMA,
        random_state=42
    )

    svm_evaluator = ClassificationEvaluator(
        model=svm.build_model(),
        model_name=svm.get_name(),
        class_labels=["Low", "Moderate", "High"],
        n_splits=N_SPLITS,
        random_state=42
    )

    svm_evaluator.evaluate(X, y)

    svm_reporter = EvaluationReporter(svm_evaluator)
    if args.command == "run":
        svm_reporter.display_results_per_fold()
        svm_reporter.display_summary()
        svm_reporter.display_confusion_matrix()
        svm_reporter.display_classification_results()
    elif args.command == "cm_all":
        svm_reporter.display_confusion_matrix()


    ########################################
    # Display overall classification results
    ########################################
    evaluators = {
        "KNN": knn_evaluator,
        "Random Forest": rf_evaluator,
        "Regularized Logistic Regression": lr_evaluator,
        "Naive Bayes": nb_evaluator,
        "Support Vector Machine": svm_evaluator
    }


    if args.command in ("run", "summary"):
        OverallReporter.display_overall_classification_results(evaluators)

    ########################################
    # Display the graphs
    ########################################
    if args.command in ("run", "summary"):
        visualizer = ResultsVisualizer()
        total_results = {
        knn.get_name(): knn_evaluator.get_summary()["mean"].to_dict(),
        random_forest.get_name(): rf_evaluator.get_summary()["mean"].to_dict(),
        logistic_regression.get_name(): lr_evaluator.get_summary()["mean"].to_dict(),
        naive_bayes.get_name(): nb_evaluator.get_summary()["mean"].to_dict(),
            svm.get_name(): svm_evaluator.get_summary()["mean"].to_dict()
        }

        visualizer.display_overall_result(total_results)


if __name__ == "__main__":
    main()
