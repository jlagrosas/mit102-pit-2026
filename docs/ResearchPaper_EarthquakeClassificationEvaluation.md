---
title: Comparative Performance Evaluation of Five Machine Learning Classification Algorithms for Classifying Earthquake Dataset 
author: Jessie Christopher E Lagrosas
date: 17 December 2026
source code: https://github.com/jlagrosas/mit102-pit-2026.git

professor: Jocelyn B. Barbosa, Ph.D.
---
# Comparative Performance Evaluation of Five Machine Learning Classification Algorithms for Classifying Earthquake Dataset


## 1. Background and Rationale

Machine learning (ML) is a branch of artificial intelligence (AI) that enables computer systems to learn from examples and past experiences by identifying patterns and relationships in datasets (Alpaydın 2021). Various ML algorithms are available, each uses different learning approaches which affects their effectiveness depending on the characteristics of the input dataset.

Among the commonly used ML classification algorithms are K-Nearest Neighbors (KNN), Random Forest, Logistic Regression, Naïve Bayes, and Support Vector Machines (SVM)(Colliot 2023). These algorithms are designed to perform classification tasks by learning from labeled training data, which refers to data containing input features together with their corresponding known categories or class labels. Although these algorithms share the common goal of predicting the class or category of a given sample, they employ different learning approaches and may therefore produce varying classification results when applied to the same dataset.

The differences in how these algorithms learn and classify data has made the evaluating and comparing of their performances important. A certain dataset applied to an algorithm may not necessarily have the same result when applied to another algorithm. Therefore, systematic evaluation is necessary to determine which algorithm is most suitable for a particular dataset and classification problem.

This project focuses on the implementation and comparative evaluation of five machine learning classification algorithms: KNN, Random Forest, Regularized Logistic Regression, Naïve Bayes, and SVM. The algorithms will be trained and tested using the dataset: the Global Earthquake Dataset (Global Earthquake Dataset (2015-2025) n.d.). Their performance will be evaluated using the following metrics: accuracy, precision, recall, specificity, sensitivity, and F1-score.

### 1.1 The Dataset: Global Earthquake Dataset (2015-2025)

This particular dataset was selected because of its relevance. Earthquakes are not just natural occurrences; they pose threat to human lives, livelihood and infrastructures. According U.S. Geological Survey (U.S. Geological Survey 2012) there are approximately 55 earthquakes around the globe daily. Understanding the potential impact of earthquakes is important in supporting disaster preparedness, risk assessment, and decision-making.

Another reason for selecting this dataset is its characteristics. It has a defined, usable predictors, with no missing or duplicate rows. Also, the dataset is a medium-sized dataset with a little over 16,000 rows, which is sufficient to train the classification models.


## 2. Methods

### 2.1 Dataset Description

Initial data quality assessment reveals the following information of the dataset:

|                            |                              |
| --                         | --                           |
| Total records              | 16,944                       |
| Missing Values             | 0                            |
| Columns / Attributes       | 9                            |
| Duplicate Rows             | 0                            |
| Date Coverage              | Mar 19, 2015 to Mar 15, 2025 |
| Impact Score Range         | 385 - 2,910                  |
| Earthquake Magnitude Range | 4.0 - 9.0                    |
| Depth (km) Range           | -1.01 to 670.81              |


---

<br />

The following columns have been identified:


| Attribute Name    |   Description     |
| --                | --                |
| Date              | The specific date when the earthquake occurred.                               |
| Time(UTC)         | The exact time of the earthquake in Coordinated Universal Time (UTC).         |
| City              | The nearest major city or reference point to the earthquake's epicenter.      |
| Country           | The country in which the earthquake occurred.                                 |
| Latitude          | The latitude coordinate of the earthquake's epicenter.                        |
| Longitude         | The longitude coordinate of the earthquake's epicenter.                       |
| Earthquake Magnitude | The strength of the earthquake on the Richter scale.                       |
| Depth (km)        | The depth at which the earthquake originated, measured in kilometers.         |
| Impact Score      | A numerical score indicating the potential severity of the earthquake.        |


---

<br />

### 2.2. Dataset Preparation

Since the initial data quality assessment contains no missing values or duplicate rows, all 16,944 rows will be used for this project. However, additional preprocessing will be performed before applying to the classification algorithms. 

#### 2.2.1. Target Variable Transformation

Since this project aims to implement and evaluation ML classification algorithms, a new target variable must be established. The dataset has an Impact Score field, which consists of numerical values representing continuous value rather than predefined classification labels. This field cannot be used for classification.

A quantile-based approach is used to divide the dataset into three groups based on the distribution of their Impact Scores. pandas `qcut()` function is used to partition the dataset into three quantile-based groups, known as tertiles, using the 33.33rd and 66.67th percentiles of the Impact Score distribution as classification boundaries.

The resulting attribute, Impact Score Category, is as follows:

```text
Records per Impact Score Category
----------------------------------------
Low         :   6,514 records ( 38.44%)
Moderate    :   5,380 records ( 31.75%)
High        :   5,050 records ( 29.80%)
```

```text
Impact Score Category Boundaries
----------------------------------------
Low         :   385.0 to 400.0
Moderate    :   400.0 to 449.0
High        :   449.0 to 2910.0
```

#### 2.2.2. Feature Selection and Scaling

The following four numerical attributes were selected as predictor variables for the classification models.

| Attribute Name        |   Description                                                                 |
| --                    | --                                                                            |
| Latitude              | Can contain decimal values, representing geographic latitude.                 |
| Longitude             | Can contain decimal values, representing geographic longitude.                |
| Earthquake Magnitude  | Can contain decimal values, representing earthquake magnitude.                |
| Depth (km)            | Can contain decimal values, representing earthquake depth in kilometers.      |

<br />

These attributes were selected as predictors because, aside from being numeric in type, they represented characteristics of earthquakes which affect the impact score. The Impact Score attribute was excluded from the predictor variables because it was used to derive the target variable. Including it as a predictor would introduce direct target leakage and potentially produce misleading classification results.

These predictors have different numerical ranges, which can affect the performance of some classification algorithms. For instance, Earthquake Magnitude typically ranges from 1 to 9, while Depth may range from a few kilometers to hundreds of kilometers. These differences in numerical ranges can influence distance calculations, particularly in K-Nearest Neighbors (KNN), where features with larger numerical ranges may have a greater influence on the calculated distances between data points.

To address these issues, feature scaling will be applied to the attributes. scikit-learn's `StandardScaler()` will be used for this purpose. Logistic Regression, K-Nearest Neighbors (KNN), and Support Vector Machine (SVM) applied scaling on the dataset before classifying.

### 2.3. Machine Learning Algorithms

The following supervised machine learning algorithms have been selected for this project:

#### 2.3.1. K-Nearest Neighbors (KNN)

K-Nearest Neighbors (KNN) is an algorithm that is commonly used for both classification and regression tasks. Its principle is to classify a new data point based on the majority class of its 'k' nearest neighbors in the feature space. 

In this study, the number of neighbors was set to five (\(k=5\)). The predicted class of an earthquake record is determined through majority voting among its five nearest neighbors.

#### 2.3.2. Random Forest

Random Forest is an algorithm that uses multiple decision trees to make predictions. In this study, the Random Forest classifier was configured with 100 decision trees. Each tree learns from a sampled subset of the training data, while randomness in feature selection introduces diversity among the trees.

#### 2.3.3. Logistric Regression

Logistic Regression is an algorithm that estimates the probability of an observation belonging to a particular class. Although Logistic Regression is commonly associated with binary classification, it can also be extended to accommodate multiclass classification problems, such as the three Impact Score categories established in this study.

#### 2.3.4. Naive Bayes

Naive Bayes is an algorithm uses probability theory to classify data into categories based on the presence or absence of certain features. 

#### 2.3.5. Support Vector Machine (SVM)

Support Vector Machine (SVM) is an algorithm that identifies decision boundaries that separate observations belonging to different classes. 


### 2.4. Evaluation Methodology

#### 2.4.1. Ten-Fold Cross-Validation

Ten-fold cross-validation was employed to evaluate the classification performance of the five machine learning algorithms.

With this approach, the dataset is divided into 10 (approximately) equal subsets, also called folds. During each iteration, nine folds are used for training the model, and the remaining fold is used for testing. The process is repeated 10-times, with each fold serving as the test set exactly once. 

#### 2.4.2. Stratification of folds

During cross-validation, stratification ensures that each fold has approximately the same proportions of Low, Moderate, and High labels as the full dataset. This avoids the scenario where a fold may end up with a disproportionate number of instances from a particular class, which could lead to biased model performance estimates. 

### 2.5. Classification Performance Evaluation Metrics

The performance of each classification algorithm was evaluated using six classification metrics: accuracy, precision, recall, specificity, sensitivity, and F1-score.

These metrics were derived from the following components of the confusion matrix.

| Component	| Description |
| ---       | ----        |
| True Positive (TP)  |	The number of correct Classifications of the positive examples. |
| True Negative (TN)  |	The number of correct classifications of negative examples.     |
| False Positive (FP)	| The number of incorrect classifications of negative examples.   |
| False Negative (FN)	| The number of incorrect classifications of positive examples    |


#### 2.5.1. Accuracy

Accuracy is a metric used to evaluate the performance of a classification model. It is the proportion of correctly classified observations relative to the total number of observations.

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

#### 2.5.2. Precision

Precision is a metric that measures the proportion of correctly classified observations relative to the total number of observations.

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

#### 2.5.3. Recall

Recall measures the proportion of actual observations belonging to a particular class that were correctly identified by the classifier.

$$
\text{Recall} = \frac{TP}{TP+FN}
$$

#### 2.5.4. Sensitivity

Sensitivity, also known as the true positive rate (TPR), is another name for recall. It measures the proportion of actual observations belonging to a particular class that were correctly identified by the classifier.

$$
\text{Sensitivity} = \frac{TP}{TP+FN}
$$

#### 2.5.5. Specificity

Specificity measures the proportion of actual observations belonging to a particular class that were correctly identified by the classifier.

$$
\text{Specificity} = \frac{TN}{TN+FP}
$$

#### 2.5.6. F1-Score

The F1-score is the harmonic mean of precision and recall. It is a metric used to evaluate the performance of a classification model.

$$
\text{F1-Score} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$


## 3. Results and Discussion

### 3.1. Classification Performance Across Cross-Validation Folds

The five classification algorithms were trained and evaluated using stratified 10-fold cross-validation. For each fold, six classification performance metrics were calculated to assess the predictive capabilities of the models.

Here's a detailed result table of each of the classification models when a 10-fold cross-validation is applied:

```text
EVALUATION RESULTS PER FOLD:  K-Nearest Neighbors
======================================================================
accuracy precision recall specificity sensitivity f1_score  fold
  93.63%    93.69% 93.37%      96.76%      93.37%   93.51%     1
  93.98%    94.11% 93.84%      96.93%      93.84%   93.96%     2
  93.98%    94.08% 93.73%      96.95%      93.73%   93.88%     3
  93.04%    93.15% 92.80%      96.48%      92.80%   92.95%     4
  93.39%    93.55% 93.13%      96.65%      93.13%   93.30%     5
  94.51%    94.52% 94.34%      97.22%      94.34%   94.41%     6
  94.39%    94.54% 94.20%      97.15%      94.20%   94.34%     7
  94.16%    94.27% 93.96%      97.03%      93.96%   94.10%     8
  93.92%    93.89% 93.69%      96.94%      93.69%   93.78%     9
  93.92%    94.03% 93.79%      96.92%      93.79%   93.90%    10

EVALUATION RESULTS PER FOLD:  Random Forest
======================================================================
accuracy precision recall specificity sensitivity f1_score  fold
  94.40%    94.50% 94.19%      97.15%      94.19%   94.33%     1
  94.69%    94.85% 94.52%      97.29%      94.52%   94.67%     2
  94.75%    94.94% 94.58%      97.32%      94.58%   94.74%     3
  93.45%    93.55% 93.19%      96.68%      93.19%   93.34%     4
  94.51%    94.50% 94.36%      97.25%      94.36%   94.42%     5
  95.34%    95.35% 95.19%      97.64%      95.19%   95.27%     6
  95.10%    95.20% 94.91%      97.51%      94.91%   95.04%     7
  94.21%    94.36% 94.03%      97.05%      94.03%   94.17%     8
  94.75%    94.83% 94.54%      97.33%      94.54%   94.67%     9
  94.51%    94.59% 94.35%      97.22%      94.35%   94.46%    10

EVALUATION RESULTS PER FOLD:  Logistic Regression
======================================================================
accuracy precision recall specificity sensitivity f1_score  fold
  91.98%    92.52% 91.60%      95.83%      91.60%   91.88%     1
  91.80%    92.21% 91.38%      95.77%      91.38%   91.69%     2
  91.86%    92.50% 91.36%      95.76%      91.36%   91.73%     3
  91.21%    91.73% 90.77%      95.45%      90.77%   91.11%     4
  91.15%    91.44% 90.69%      95.46%      90.69%   90.97%     5
  91.85%    92.14% 91.48%      95.82%      91.48%   91.69%     6
  92.21%    92.52% 91.85%      96.00%      91.85%   92.10%     7
  91.79%    92.45% 91.32%      95.73%      91.32%   91.66%     8
  91.15%    91.29% 90.81%      95.49%      90.81%   91.00%     9
  91.68%    91.87% 91.41%      95.74%      91.41%   91.57%    10

EVALUATION RESULTS PER FOLD:  Naive Bayes
======================================================================
accuracy precision recall specificity sensitivity f1_score  fold
  90.56%    90.98% 90.05%      95.14%      90.05%   90.32%     1
  90.27%    90.53% 89.74%      95.02%      89.74%   89.99%     2
  90.74%    91.20% 90.22%      95.22%      90.22%   90.54%     3
  90.09%    90.52% 89.49%      94.90%      89.49%   89.84%     4
  90.02%    90.37% 89.38%      94.89%      89.38%   89.71%     5
  90.85%    91.14% 90.37%      95.31%      90.37%   90.61%     6
  90.79%    91.17% 90.30%      95.27%      90.30%   90.61%     7
  89.67%    90.10% 89.24%      94.69%      89.24%   89.51%     8
  91.38%    91.59% 90.82%      95.59%      90.82%   91.07%     9
  92.03%    92.40% 91.59%      95.90%      91.59%   91.87%    10

EVALUATION RESULTS PER FOLD:  Support Vector Machine
======================================================================
accuracy precision recall specificity sensitivity f1_score  fold
  92.80%    93.39% 92.38%      96.26%      92.38%   92.76%     1
  92.74%    93.23% 92.32%      96.27%      92.32%   92.65%     2
  92.86%    93.54% 92.36%      96.28%      92.36%   92.78%     3
  92.09%    92.75% 91.69%      95.92%      91.69%   92.07%     4
  92.09%    92.69% 91.65%      95.95%      91.65%   91.99%     5
  93.51%    94.02% 93.15%      96.63%      93.15%   93.49%     6
  93.21%    93.83% 92.70%      96.47%      92.70%   93.10%     7
  92.33%    93.10% 91.78%      95.99%      91.78%   92.23%     8
  93.57%    94.03% 93.11%      96.68%      93.11%   93.45%     9
  93.68%    94.11% 93.38%      96.75%      93.38%   93.66%    10
```


### 3.2 Overall Classification Performance

The overall classification performance of each algorithm was determined by calculating the arithmetic mean of the evaluation metrics obtained across the ten cross-validation folds.

The following table presents the overall classification results:

```text
OVERALL CLASSIFICATION RESULTS
==========================================================================================
                        Accuracy  Precision  Recall  Specificity  Sensitivity  F1-Score
K-Nearest Neighbors       93.89%     93.98%  93.69%       96.90%       93.69%    93.81%
Random Forest             94.57%     94.67%  94.39%       97.24%       94.39%    94.51%
Logistic Regression       91.67%     92.07%  91.27%       95.71%       91.27%    91.54%
Naive Bayes               90.64%     91.00%  90.12%       95.19%       90.12%    90.41%
Support Vector Machine    92.89%     93.47%  92.45%       96.32%       92.45%    92.82%
```

Re-arranging the classifieres in descending order based on the Accuracy:

| Rank  | Classifier               | Accuracy|
|------ |------------              |----------|
| 1     | Random Forest            | 94.57%   |
| 2     | K-Nearest Neighbors      | 93.89%   |
| 3     | Support Vector Machine   | 92.89%   |
| 4     | Logistic Regression      | 91.67%   |
| 5     | Naive Bayes              | 90.64%   |


Re-arranging the classifiers in descending order based on their F1-scores:

| Rank  | Classifier               | F1-Score |
|------ |------------              |----------|
| 1     | Random Forest            | 94.51%   |
| 2     | K-Nearest Neighbors      | 93.81%   |
| 3     | Support Vector Machine   | 92.82%   |
| 4     | Logistic Regression      | 91.54%   |
| 5     | Naive Bayes              | 90.41%   |


### 3.3 Interpretation

Random Forest achieved the highest overall performance across all six evaluation metrics. It obtained a mean accuracy of 94.57% and a mean F1-score of 94.51%, indicating its effectiveness in correctly classifying earthquake records while maintaining a balance between precision and recall.

Random Forest led on all six reported measures. Its mean F1-score is 0.70 percentage points higher than KNN's and 4.10 percentage points higher than Naive Bayes's. 

KNN ranked second, achieving a mean accuracy of 93.89% and a mean F1-score of 93.81%. The difference between Random Forest and KNN in terms of F1-scores is only 0.70 percentage score, a very small margin.  This shows that KNN is also a competitive classifier. 

SVM ranked third, with a mean F1-score of 92.82%, followed by Regularized Logistic Regression at 91.54% and Naïve Bayes at 90.41%.


CLASSIFIER PERFORMANCE RANKING
```text
-----------------------------------------------------------------
1. Random Forest                      F1-Score: 94.51%
2. KNN                                F1-Score: 93.81%
3. Support Vector Machine             F1-Score: 92.82%
4. Regularized Logistic Regression    F1-Score: 91.54%
5. Naive Bayes                        F1-Score: 90.41%
-----------------------------------------------------------------
```


## Best Classifier Summary
```text
-----------------------------------------------------------------
Highest Accuracy : Random Forest (94.57%)
Highest F1-Score : Random Forest (94.51%)
```
<br />
<img src="PerformanceSummary.png" alt="Performance Summary" width="600" />


The bar chart compares how the five machine learning algorithms classify the dataset into Low, Moderate, and High Impact Score categories. Each group shows the algorithm’s average accuracy, precision, recall, specificity, sensitivity, and F1-score across 10 cross-validation folds. Random Forest led on all reported metrics. K-Nearest Neighbors followed closely, followed by Support Vector Machine, Logistic Regression, and Naïve Bayes. All five models achieved over 90% accuracy, with Random Forest showing the strongest overall performance on this dataset.

### 3.4. Confusion Matrix of the Best Classifier

The confusion matrix was constructed by aggregating the predictions obtained from the testing partitions of all ten cross-validation folds. Consequently, each of the 16,944 earthquake records contributed exactly one out-of-fold prediction to the confusion matrix.

```text
CONFUSION MATRIX:  Random Forest
======================================================================
                 Predicted Low  Predicted Moderate  Predicted High
Actual Low                6329                 180               5
Actual Moderate            341                4927             112
Actual High                 23                 259            4768
```

Calculating for the Recall of each class:

| Class     | Calculation                     | Recall   |
|---        |---                              |---       |
| Low       | 6,329 ÷ (6,329 + 180 + 5)       | 97.16%   |
| Moderate  | 4,927 ÷ (341 + 4,927 + 112)     | 91.58%   |
| High      | 4,768 ÷ (23 + 259 + 4,768)      | 94.42%   |


Random Forest correctly classified 4,927 of 5,380 Moderate events (91.58%), with 341 assigned to Low and 112 to High. It also correctly classified 4,768 of 5,050 High events (94.42%), the most of the five classifiers. Of the remaining High events, it assigned 259 to Moderate and 23 to Low. 

## 4. Conclusion and Recommendations

Of the five classification models, trained and tested using ten-fold cross-validation, Random Forest is the best classifier for the Global Earthquake dataset. With 100 trees, it achieved the highest (mean) F1-score (94.51%) and accuracy (94.57%) and correctly identified the most High-category events in the comparison.


## Resources

1. Alpaydın, Ethem. 2021. Machine Learning. Revised and updated edition. The MIT Press Essential Knowledge Ser. Cambridge, Massachusetts: The MIT Press.

2. Colliot, Olivier, ed. 2023. Machine Learning for Brain Disorders. Neuromethods. New York: Springer Nature.

3. Global Earthquake Dataset (2015-2025). n.d. Retrieved December 5, 2026. https://www.kaggle.com/datasets/gauravkumar2525/global-earthquake-dataset-2015-2025.

4. U.S. Geological Survey. 2012. https://www.usgs.gov/faqs/why-are-we-having-so-many-or-so-few-earthquakes-has-naturally-occurring-earthquake-activity.

5. Lagrosas, Jessie Christopher. 2026. Earthquake Classification Evaluation. GitHub. https://github.com/jlagrosas/mit102-pit-2026.
