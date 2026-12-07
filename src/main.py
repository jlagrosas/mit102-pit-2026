from pathlib import Path
import argparse

from classifiers.knn_classifier import KNNClassifier
from classifiers.random_forest_classifier import RandomForestClassifier
from classifiers.logistic_regression_classifier import LogisticRegressionClassifier
from classifiers.naive_bayes_classifier import NaiveBayesClassifier
from classifiers.svm_classifier import SVMClassifier
from visualizers.results_visualizer import ResultsVisualizer
from data.data_preparation import DataPreparation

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

    parser = argparse.ArgumentParser(
        description="Earthquake Impact Classification System",
        epilog="""
            Examples:
            python main.py run
            python main.py basic_info
            python main.py cm_all
        """,
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        "command",
        choices=["run", "basic_info", "cm_all"],
    )

    args = parser.parse_args()

    # Load and prepare dataset using the DataPreparation class
    data_preparation = DataPreparation(DATASET_PATH)
    data_preparation.load_dataset()
    
    X, y = data_preparation.prepare_data()

    # Display dataset information only when basic_info is requested.
    if args.command == "basic_info":
        return

    # Run classifiers only when the command is "run".
    # Create one visualizer for both classifiers
    visualizer = ResultsVisualizer()

    total_results = {}

    # ==========================================
    # 1. K-NEAREST NEIGHBORS
    # ==========================================

    print("\n\nRunning KNN Classifier...")
    print("Performing 10-Fold Cross Validation...")

    knn = KNNClassifier(k=K_VALUE)

    knn_results = knn.evaluate(
        X,
        y,
        n_splits=N_SPLITS
    )

    if args.command == "run":
        visualizer.display_results(knn.get_name(), knn_results)
        total_results[knn.get_name()] = knn_results

    # Display evaluation per fold
    print("\nKNN EVALUATION RESULTS PER FOLD")
    knn.display_results_per_fold()

    print("\nKNN CONFUSION MATRIX")
    print(knn.get_confusion_matrix())



    # ==========================================
    # 2. RANDOM FOREST
    # ==========================================

    print("\n\nRunning Random Forest Classifier...")
    print("Performing 10-Fold Cross Validation...")

    random_forest = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=42
    )

    rf_results = random_forest.evaluate(
        X,
        y,
        n_splits=N_SPLITS
    )

    if args.command == "run":
        visualizer.display_results(random_forest.get_name(), rf_results)
        total_results[random_forest.get_name()] = rf_results

    # Display evaluation per fold
    print("\nRANDOM FOREST EVALUATION RESULTS PER FOLD")
    random_forest.display_results_per_fold()

    print("\nRANDOM FOREST CONFUSION MATRIX")
    print(random_forest.get_confusion_matrix())

    # ==========================================
    # 3. REGULARIZED LOGISTIC REGRESSION
    # ==========================================

    print("\n\nRunning Regularized Logistic Regression...")
    print("Performing 10-Fold Cross Validation...")

    logistic_regression = LogisticRegressionClassifier(
        C=C_VALUE,
        max_iter=MAX_ITER,
        random_state=42
    )

    lr_results = logistic_regression.evaluate(
        X,
        y,
        n_splits=N_SPLITS
    )

    if args.command == "run":
        visualizer.display_results(logistic_regression.get_name(), lr_results)
        total_results[logistic_regression.get_name()] = lr_results

    # Display evaluation per fold
    print("\nLOGISTIC REGRESSION EVALUATION RESULTS PER FOLD")
    logistic_regression.display_results_per_fold()

    print("\nLOGISTIC REGRESSION CONFUSION MATRIX")
    print(logistic_regression.get_confusion_matrix())

    # ==========================================
    # 4. NAIVE BAYES
    # ==========================================

    print("\n\nRunning Naive Bayes Classifier...")
    print("Performing 10-Fold Cross Validation...")

    naive_bayes = NaiveBayesClassifier(
        var_smoothing=1e-9
    )

    nb_results = naive_bayes.evaluate(
        X,
        y,
        n_splits=N_SPLITS
    )

    if args.command == "run":
        visualizer.display_results(naive_bayes.get_name(), nb_results)
        total_results[naive_bayes.get_name()] = nb_results

    # Display evaluation per fold
    print("\nNAIVE BAYES EVALUATION RESULTS PER FOLD")
    naive_bayes.display_results_per_fold()

    print("\nNAIVE BAYES CONFUSION MATRIX")
    print(naive_bayes.get_confusion_matrix())

    # ==========================================
    # 5. SUPPORT VECTOR MACHINE
    # ==========================================

    print("\n\nRunning Support Vector Machine...")
    print("Performing 10-Fold Cross Validation...")

    svm = SVMClassifier(
        C=SVM_C,
        kernel=SVM_KERNEL,
        gamma=SVM_GAMMA,
        random_state=42
    )

    svm_results = svm.evaluate(
        X,
        y,
        n_splits=N_SPLITS
    )

    if args.command == "run":
        visualizer.display_results(svm.get_name(), svm_results)
        total_results[svm.get_name()] = svm_results

    # Display evaluation per fold
    print("\nSUPPORT VECTOR MACHINE EVALUATION RESULTS PER FOLD")
    svm.display_results_per_fold()

    print("\nSUPPORT VECTOR MACHINE CONFUSION MATRIX")
    print(svm.get_confusion_matrix())

    # Display the comparative evaluation summary only in full run mode.
    if args.command == "run":
        visualizer.display_overall_result(total_results)

if __name__ == "__main__":
    main()
