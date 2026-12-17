# Classifying earthquake impact

Comparative evaluation of five classifiers · MIT 102 Advanced Database Systems

---

## The dataset

The Global Earthquake Dataset contains **16,944 records** dated March 19, 2015 through March 15, 2025. The CSV has nine columns and contains zero missing values and zero duplicate rows.

| Fields | Example |
| --- | --- |
| Date and UTC time | March 15, 2025 at 16:28:36 UTC |
| City or location and country | 55 km NNW of Finschhafen, Papua New Guinea |
| Latitude and longitude | −6.1233°, 147.5932° |
| Magnitude and depth | 5.1 and 59.033 km |
| Impact Score | 400 |

[Project CSV](../data/raw/earthquake_dataset.csv) · [Kaggle dataset](https://www.kaggle.com/datasets/gauravkumar2525/global-earthquake-dataset-2015-2025/data)

---

## Preparing the dataset

Pandas `qcut` divides the Impact Score distribution at the 33⅓ and 66⅔ percentiles. Records with the same score stay together, so ties at the cutoffs make the groups uneven.

| Target class | Impact Score | Records | Share |
| --- | ---: | ---: | ---: |
| Low | 385–400 | 6,514 | 38.44% |
| Moderate | Above 400 through 449 | 5,380 | 31.75% |
| High | Above 449 through 2,910 | 5,050 | 29.80% |

The preparation step checks for missing predictors or labels and retains all 16,944 records. **X** contains latitude, longitude, magnitude, and depth. **y** contains the derived impact category. The original Impact Score is used only to create the labels. The example score of 400 belongs to Low.

---

## How data reaches each classifier

**CSV → four predictors and one label per record → stratified 10-fold cross-validation → held-out predictions**

- All five classifiers use the same shuffled splits with seed 42. Stratification keeps class proportions similar across folds.
- Each round fits a fresh model on nine folds and predicts the remaining fold. Each record receives one held-out prediction per classifier.
- KNN, logistic regression, and SVM fit their standardization step on the training fold and apply it to the held-out fold. Random Forest and Gaussian Naive Bayes receive the four features directly.
- The evaluator averages metrics across folds and pools the held-out predictions into a confusion matrix. Rows show actual classes, columns show predicted classes, and diagonal counts are correct predictions.

---

## K-Nearest Neighbors

KNN predicts the class by majority vote among the **five nearest training records** in standardized feature space.

| Actual ↓ / Predicted → | Low | Moderate | High |
| --- | ---: | ---: | ---: |
| Low | 6,304 | 197 | 13 |
| Moderate | 372 | 4,873 | 135 |
| High | 29 | 289 | 4,732 |

**93.89% accuracy · 93.81% macro F1.** Its most frequent error was predicting Low for 372 Moderate events.

---

## Random Forest

Random Forest combines predictions from **100 decision trees**, which can split on feature thresholds and capture interactions among predictors.

| Actual ↓ / Predicted → | Low | Moderate | High |
| --- | ---: | ---: | ---: |
| Low | 6,329 | 180 | 5 |
| Moderate | 341 | 4,927 | 112 |
| High | 23 | 259 | 4,768 |

**94.57% accuracy · 94.51% macro F1.** It correctly identified 4,768 of 5,050 High events, the most among the five models.

---

## Regularized Logistic Regression

Logistic regression uses linear decision boundaries in standardized feature space, with **L2 regularization**, `C=1`, and a maximum of 1,000 iterations.

| Actual ↓ / Predicted → | Low | Moderate | High |
| --- | ---: | ---: | ---: |
| Low | 6,355 | 159 | 0 |
| Moderate | 691 | 4,511 | 178 |
| High | 70 | 314 | 4,666 |

**91.67% accuracy · 91.54% macro F1.** It assigned 691 Moderate events to Low and correctly classified 4,511 of 5,380 Moderate events.

---

## Gaussian Naive Bayes

Gaussian Naive Bayes estimates each class probability using Gaussian feature distributions and assumes the features are independent within each class. It uses variance smoothing of `1e-9`.

| Actual ↓ / Predicted → | Low | Moderate | High |
| --- | ---: | ---: | ---: |
| Low | 6,362 | 0 | 152 |
| Moderate | 740 | 4,482 | 158 |
| High | 88 | 448 | 4,514 |

**90.64% accuracy · 90.41% macro F1.** It assigned 152 Low events to High, the largest count for that error among the five models.

---

## Support Vector Machine

SVM uses a **radial basis function kernel** to learn nonlinear boundaries in standardized feature space, with `C=1` and `gamma="scale"`.

| Actual ↓ / Predicted → | Low | Moderate | High |
| --- | ---: | ---: | ---: |
| Low | 6,406 | 108 | 0 |
| Moderate | 592 | 4,774 | 14 |
| High | 70 | 421 | 4,559 |

**92.89% accuracy · 92.82% macro F1.** It correctly classified 6,406 Low events, the most among the five models, while assigning 421 High events to Moderate.

---

## Comparing the results

Mean percentages across the 10 folds, ranked by macro F1.

| Rank | Classifier | Accuracy | Precision | Recall | Specificity | Sensitivity | F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Random Forest | 94.57% | 94.67% | 94.39% | 97.24% | 94.39% | **94.51%** |
| 2 | KNN | 93.89% | 93.98% | 93.69% | 96.90% | 93.69% | 93.81% |
| 3 | SVM | 92.89% | 93.47% | 92.45% | 96.32% | 92.45% | 92.82% |
| 4 | Logistic Regression | 91.67% | 92.07% | 91.27% | 95.71% | 91.27% | 91.54% |
| 5 | Naive Bayes | 90.64% | 91.00% | 90.12% | 95.19% | 90.12% | 90.41% |

Macro averaging gives Low, Moderate, and High equal weight. Macro F1 averages the three class-level F1 scores, each of which balances precision and recall. The evaluator calculates specificity one class at a time against the other two, then averages it. It reports sensitivity using the same calculation as recall.

---

## What the project found

**Random Forest performed best in this comparison.** It led in both accuracy and macro F1, finishing **0.70 percentage points** ahead of KNN on macro F1.

Moderate had the lowest class recall for every model. Even Random Forest classified 341 Moderate events as Low and 259 High events as Moderate. Those counts show where the leading model still struggled to distinguish neighboring categories.

The results describe how well the five configurations reproduced dataset-defined Impact Score categories on held-out records from the same dataset. Performance on future earthquakes remains untested.

Results reproduced with `python src/main.py run`. [Evaluation entry point](../src/main.py) · [Project overview](../README.md)
