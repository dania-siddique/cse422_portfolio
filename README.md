# Disease Classification: Did the Models Learn Anything?

A machine learning course project, revisited. Five classifiers trained to predict a patient's disease type (A, B or C) all scored about 33%, which is what random guessing gets. This project tests **whether the models failed or whether the data has nothing to learn**, and shows that it is the data.

**Course:** CSE422 Artificial Intelligence, BRAC University, Summer 2025
**Team:** Dania Siddique and Ahsan Habib (Group I). This repository is my rework of our submission. The baseline, cross-validation, permutation test and real-data comparison are new.

![Course dataset: no model beats the baseline](figures/course_models_vs_baseline.png)

## The finding

The course dataset (1,800 patients, 8 features) has **no relationship between its features and the disease type**. Four independent checks agree:

| Check | Course dataset | What it means |
|---|---|---|
| Best model vs. "always guess the most common class" | 35.3% vs. 35.2% | No model beats a classifier that ignores the features |
| ROC AUC (best model) | 0.52 | 0.50 is a coin flip |
| Permutation test (200 shuffles) | p = 0.83 | Real labels score the same as shuffled ones |
| K-means vs. true labels (Adjusted Rand Index) | 0.0003 | Clusters have nothing to do with disease type |

All five ANOVA and three chi-squared tests between features and disease type are also non-significant (every p > 0.25).

![Permutation test on the course dataset](figures/permutation_course.png)

## Proof that the pipeline works

To rule out a bug, the **identical code** (same preprocessing, same six models, same cross-validation, same permutation test) runs on the [UCI Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease) dataset:

| | Course dataset | UCI Heart Disease |
|---|---|---|
| Baseline accuracy | 35.2% | 54.1% |
| Best model accuracy (5-fold CV) | 35.3% | **84.8%** (Logistic Regression) |
| Best model ROC AUC | 0.52 | **0.91** |
| Permutation p-value | 0.83 | **0.005** |

![UCI Heart Disease: every model beats the baseline](figures/uci_models_vs_baseline.png)

The pipeline learns well on real data. The course data simply contains no signal.

## What changed from the original submission

The original notebook ranked the models on a single 70/30 split and concluded that the Neural Network performed best (35.0%), that the data showed "good separability", and that the clusters were "meaningful". This version:

- **Adds a baseline**, so every score is compared with chance.
- **Uses 5-fold stratified cross-validation** with standard deviations. The original "best" model, the Neural Network, is among the weakest under CV (32.8%). The ranking was noise.
- **Adds a permutation test**, which tests directly whether the features carry any information.
- **Runs the same pipeline on a real dataset** as a control.
- **Removes regression on class labels.** Predicting the labels 0/1/2 with linear regression treats unordered categories as numbers.
- **Removes duplicate preprocessing.** The original prepared the data twice, and the first version was never used.
- **Keeps all preprocessing inside a scikit-learn `Pipeline`**, so imputation and scaling are fitted on training folds only.

## Methods

- **Preprocessing:** median imputation and standard scaling for numeric features; most-frequent imputation and one-hot encoding for nominal features; ordinal encoding for activity level (Low < Moderate < High).
- **Models:** K-Nearest Neighbours, Decision Tree, Logistic Regression, Gaussian Naive Bayes and a Multi-layer Perceptron (100–50 hidden units), with the same settings as the original project, plus a most-frequent-class baseline.
- **Evaluation:** 5-fold stratified CV (accuracy, macro F1, ROC AUC), confusion matrices and ROC curves on a 70/30 hold-out, a 200-run label-permutation test, and K-means with PCA.

## Repository layout

```
notebook.ipynb      the full analysis, top to bottom (outputs included)
src/pipeline.py     data loading, preprocessing, models and evaluation, shared by both datasets
tests/              12 pytest tests: data loading, no-leakage preprocessing, and both findings
data/               course dataset and UCI Heart Disease (Cleveland)
figures/            charts saved by the notebook
```

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

A full run takes about a minute. To run the tests (about 45 seconds):

```bash
python -m pytest -v
```

## Lesson

Before comparing models, compare them with a baseline that knows nothing. If nothing beats it, check whether there is anything to learn at all, and test that directly.

## Data

- **Course dataset:** provided for the CSE422 project. Source unknown; the unrealistic minimum BMI (7.5) suggests it is synthetic.
- **UCI Heart Disease:** Janosi, A., Steinbrunn, W., Pfisterer, M. & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0)
