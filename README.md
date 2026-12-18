# Comparative Performance Evaluation of Five Machine Learning Classification Algorithms Applied to an Earthquake Dataset

This project aims to compare the performance of the five algorithms and determine the best algorithm for the given dataset.

This project is for the course **MIT 102: Advanced Database Systems**.
<br />Professor: **Jocelyn B. Barbosa, Ph.D.**

See [Research Paper](docs/ResearchPaper_EarthquakeClassificationEvaluation.md), in md.

## Algorithms

The following algorithms are considered for this project:

- K-Nearest Neighbors (KNN)
- Random Forest
- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)

## The dataset

The dataset used in this project is the Global Earthquake Dataset from 2015 to 2025. It contains information about earthquakes that have occurred worldwide.

The dataset will be used to train and test the five algorithms.

Source: https://www.kaggle.com/datasets/gauravkumar2525/global-earthquake-dataset-2015-2025/data

Location of the dataset: [data/earthquake_data.csv](data/earthquake_data.csv)

## Evaluation Criteria

The performance of each algorithm will be evaluated based on the following criteria:

- Accuracy
- Precision
- Recall
- specificity
- sensitivity
- F1-score


## Additional Documentation

Other documents can be found in the [docs](docs) directory. 

Research Paper: [docs/ResearchPaper_EarthquakeClassificationEvaluation.pdf](docs/ResearchPaper_EarthquakeClassificationEvaluation.pdf)

## Pre-requisites

- Python (version used during the creation of this project: Python 3.14.8)
- Git

<br /><br />


# Getting Started

## Cloning this repository

```bash
git clone <repository-url>
```

## Environment Setup

Create the environment for this project. The steps may differ on another OS, these steps worked on a mac_os.

Create the virtual environment

```
python3 -m venv .venv
```

Activate virtual environment
```
source .venv/bin/activate
```

Install requirements.txt
```
cd src
pip install -r requirement.txt
```

Running the app
go to the src folder of the project, and run
```
python main.py
```

## Resources:

- https://docs.github.com/en/get-started/quickstart/fork-a-repo
- https://docs.github.com/en/get-started/quickstart/contributing-to-a-repository

