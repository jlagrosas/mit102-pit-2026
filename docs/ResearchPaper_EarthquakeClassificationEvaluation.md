# Comparative Performance Evaluation of Five Machine Learning Classification Algorithms for Classifying Earthquake Dataset



## 1. Background and Raionale

Machine learning (ML) is a branch of artificial intelligence (AI) that enables computer systems to learn from examples and past experiences by identifying patterns and relationships in datasets (Alpaydın 2021). Various ML algorithms are available, each uses different learning approaches which affects their effectiveness depending on the characteristics of the input dataset.

Among the commonly used ML classification algorithms are K-Nearest Neighbors (KNN), Random Forest, Logistic Regression, Naïve Bayes, and Support Vector Machines (SVM)(Colliot 2023). These algorithms are designed to perform classification tasks by learning from labeled training data, which refers to data containing input features together with their corresponding known categories or class labels. Although these algorithms share the common goal of predicting the class or category of a given sample, they employ different learning approaches and may therefore produce varying classification results when applied to the same dataset.

The differences in how these algorithms learn and classify data has made the evaluating and comparing of their performances important. A certain dataset applied to an algorithm may not necessarily have the same result when applied to another algorithm. Therefore, systematic evaluation is necessary to determine which algorithm is most suitable for a particular dataset and classification problem.

This project focuses on the implementation and comparative evaluation of five machine learning classification algorithms: KNN, Random Forest, Regularized Logistic Regression, Naïve Bayes, and SVM. The algorithms will be trained and tested using the dataset: the Global Earthquake Dataset (Global Earthquake Dataset (2015-2025) n.d.). Their performance will be evaluated using the following metrics: accuracy, precision, recall, specificity, sensitivity, and F1-score.

### The Dataset: Global Earthquake Dataset (2015-2025)

This particular dataset was selected because of its relevance. Earthquakes are not just natural occurrences; they pose threat to human lives, livelihood and infrastructures. According U.S. Geological Survey (U.S. Geological Survey 2012) there are approximately 55 earthquakes around the globe daily. Understanding the potential impact of earthquakes is important in supporting disaster preparedness, risk assessment, and decision-making.

Another reason for selecting this dataset is its characteristics. It has a defined, usable predictors, with no missing or duplicate rows. Also, the dataset is a medium-sized dataset with a little over 16,000 rows, which is sufficient to train the classification models.


## Methods

### 2.1 Dataset Description

Initial data quality assessment reveals the following information of the dataset:

|                       |                   |
| --                    | --                |
| Total records         | 16,944            |
| Missing Values        | 0                 |
| Columns / Attributes  | 9                 |
| Duplicate Rows        | 0                 |
| Date Coverage         | Mar 19, 2015 to Mar 15, 2025 |
| Impact Score Range    | 385 - 2,910       |
| Earthquake Magnitude Range | 4.0 - 9.0 |
| Depth (km) Range |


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

#### A New Target Class

Since this project aims to implement and evaluation ML classification algorithms, a new target variable must be established. The dataset has an Impact Score field, which consists of numerical values representing continuous value rather than predefined classification labels. This field cannot be used for classification.

A quantile-based approach is used to divide the dataset into three groups based on the distribution of their Impact Scores. This approach uses tertiles to establish the category boundaries based on the 33.33rd and 66.67th percentiles of the Impact Score distribution.


```text
Records per Impact Score Category
----------------------------------------
High      :    6,514 records ( 38.44%)
Moderate  :    5,380 records ( 31.75%)
Low       :    5,050 records ( 29.80%)
```


To make the dataset suitable for classification, the numerical values of Impact Score will be transformed into three (3) categories: Low, Moderate, and High. The resulting attribute, named Impact Score Category, will be the new target variable that the classification algorithms will learn to predict.

The original Impact Score attribute will be excluded from the list of independent variables to prevent target leakages during training and evaluation.


#### Feature Scaling the Predictors

The following attributes have been selected as predictor features for the classification: Earthquake Magnitude, Depth (km), Latitude, and Longitude.

---
<br />
The following attributes have been selected to be the predictor variables:

| Attribute Name    |   Description                                                                 |
| --                | --                                                                            |
| Latitude          | Can contain decimal values, representing geographic latitude.                 |
| Longitude         | Can contain decimal values, representing geographic longitude.                |
| Earthquake Magnitude | Can contain decimal values, representing earthquake magnitude.             |
| Depth (km)        | Can contain decimal values, representing earthquake depth in kilometers.      |

<br />

These attributes have different numerical ranges, which can affect the performance of some classification algorithms. For instance, Earthquake Magnitude typically ranges from 1 to 9, while Depth may range from a few kilometers to hundreds of kilometers. These differences in numerical ranges can influence distance calculations, particularly in K-Nearest Neighbors (KNN), where features with larger numerical ranges may have a greater influence on the calculated distances between data points.

To address these issues, depending on the algorithm, feature scaling will be applied to the attributes. 


## Results and Discussion




CLASSIFIER PERFORMANCE RANKING
-----------------------------------------------------------------
1. Random Forest                      F1-Score: 94.51%
2. KNN                                F1-Score: 93.81%
3. Support Vector Machine             F1-Score: 92.82%
4. Regularized Logistic Regression    F1-Score: 91.54%
5. Naive Bayes                        F1-Score: 90.41%
-----------------------------------------------------------------

<br />
<img src="PerformanceSummary.png" alt="Performance Summary" width="600" />


## Resources

1. Alpaydın, Ethem. 2021. Machine Learning. Revised and updated edition. The MIT Press Essential Knowledge Ser. Cambridge, Massachusetts: The MIT Press.

2. Colliot, Olivier, ed. 2023. Machine Learning for Brain Disorders. Neuromethods. New York: Springer Nature.

3. Global Earthquake Dataset (2015-2025). n.d. Retrieved December 5, 2026. https://www.kaggle.com/datasets/gauravkumar2525/global-earthquake-dataset-2015-2025.

4. U.S. Geological Survey. 2012. https://www.usgs.gov/faqs/why-are-we-having-so-many-or-so-few-earthquakes-has-naturally-occurring-earthquake-activity.

5. Lagrosas, Jessie Christopher. 2026. Earthquake Classification Evaluation. GitHub. https://github.com/jlagrosas/mit102-pit-2026.