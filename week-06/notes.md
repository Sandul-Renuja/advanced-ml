# Week 06 - Classification & Cross-Validation
Date: `27-10-2026`

## Overview

This week we moved from regression to classification, using different types of models on the breast cancer dataset. Along the way we compared real-time, serverless and batch inference, and spent most of the session on why we use cross-validation: how sampling makes a training set representative of the population, and how K-fold and grid search cross-validation check that a model holds up beyond one lucky split.

## Key Concepts

**Inference types:** real-time, serverless and batch inference are three ways of running a model in production. They differ in how the compute is hosted, the latency we get and what it costs.

**Population vs sample:** the population is everyone we want the model to work for. Our training data is only a part of it, so the sample has to represent the whole population.

**Sampling techniques:**
- Simple random sampling
- Stratified sampling

**Cross-validation:** training and testing the model several times on different splits of the data, so the score doesn't depend on one particular split. Techniques we covered:
- K-fold cross-validation
- Grid search cross-validation

## What I Learnt

### Real-time vs serverless vs batch inference

**Real-time inference**
- Dedicated servers running 24x7
- Ultra low latency, but high computation cost
- Example: traffic image analysis
- AWS: dedicated EC2, SageMaker real-time endpoints

**Serverless inference**
- Serverless endpoints, pay as you go
- Can't deploy very large models
- Example: an ML powered prediction in finance automation, where a slight latency is fine
- AWS: Lambda + S3, Lambda + ECR, SageMaker serverless endpoint

**Batch inference**
- We run inference on a batch of data at once
- High latency, and the cost is per job
- Example: fraud detection on a set of daily transactions
- AWS: Lambda durable functions, Step Functions, SageMaker batch transform job
- The same setup works for preprocessing jobs, ETL pipelines and any data transformation task

### Why we use cross-validation

A single train-test split gives us one score, and that score depends on which rows happened to land in the test set. Cross-validation repeats the train and test step over several different splits, so we can see whether the model performs about the same every time.

To see why the sample matters, take the breast cancer dataset:
- The population is all females in the US.
- The training data contains only a part of that population.

We use sampling techniques to make sure the sample we take is representative of the whole population.

### Sampling techniques

**Simple random sampling:** every row has an equal chance of being picked.

**Stratified sampling:** we first divide the population into groups (strata), then take random samples from each one. That way every group is represented properly.

If we have data from the whole of Sri Lanka, we can divide it into strata like:
- by province or district
- by gender

```mermaid
flowchart TB
    subgraph SL["Sri Lanka (population)"]
        direction TB
        subgraph WP["Western Province"]
            direction TB
            WP_M["Male"]
            WP_F["Female"]
        end
        subgraph CP["Central Province"]
            direction TB
            CP_M["Male"]
            CP_F["Female"]
        end
        subgraph SP["Southern Province"]
            direction TB
            SP_M["Male"]
            SP_F["Female"]
        end
    end

    classDef country fill:#b7cba9,stroke:#4f6f44,stroke-width:2px,color:#000;
    classDef province fill:#c9dcf5,stroke:#5b7fb5,stroke-width:2px,color:#000;
    classDef gender fill:#fff0c7,stroke:#d6a72c,stroke-width:2px,color:#000;

    class SL country;
    class WP,CP,SP province;
    class WP_M,WP_F,CP_M,CP_F,SP_M,SP_F gender;
```

If we pick random samples from each of these strata, we can accurately represent all the provinces and people in Sri Lanka when collecting data for training.

Another example is account prediction, where the strata could be:
- supplier-wise
- country-wise
- document type (invoice, credit note, etc.)

### Cross-validation techniques

**K-fold cross-validation**

We split the data into K folds, train on K-1 of them and test on the remaining one. Then we repeat that K times, with a different fold as the test set each time. With 10 folds, we train on 9 out of 10 and test on the remaining one, ten times over.

![A grid of 10 runs by 10 folds. In each run nine folds are blue (training) and one fold is green (test). The green test fold moves one place to the right on every run, from fold 1 in run 1 to fold 10 in run 10, and each run ends with its own score.](assets/k-fold-cross-validation.svg)

The model accuracy should be roughly the same in all the runs. If one run is much worse than the others, the model is sensitive to which data it sees.

**Grid search cross-validation**

Here we try different values of a hyperparameter and cross-validate each one, then keep the best. For example, for alpha (the regularisation strength from Ridge and Lasso) we can try values like 0.1, 0.01 and 0.001.

### Practical

Breast cancer classification with scikit-learn: [Notebook](classification.ipynb). The dataset ships with scikit-learn (569 samples, 30 numeric features), and the notebook reverses the labels so that 1 means malignant.

What the notebook does:
- Splits the data with `stratify=y`, so benign and malignant keep about the same proportions in the train and test sets (455 training rows, 114 test rows).
- Compares three models: a baseline that always predicts the most common class, logistic regression, and a random forest.
- Uses stratified 5-fold cross-validation on the training set. Every fold has 91 validation rows, with the same malignant fraction (0.374) as the training data.
- Wraps scaling and the classifier in a `Pipeline`, so within each fold the scaler learns only from that fold's training rows.

Cross-validation on the training set (mean over the 5 folds):

| Model | Accuracy | ROC AUC |
|---|---|---|
| Baseline | 0.626 | 0.500 |
| Logistic regression | 0.974 | 0.996 |
| Random forest | 0.963 | 0.989 |

Logistic regression scored the best, so it was the model picked, and then everything was evaluated once on the held-out test set:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Baseline | 0.632 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 |
| Random forest | 0.965 | 1.000 | 0.905 | 0.950 | 0.994 |

The baseline gets decent accuracy (around 63%) without finding a single malignant case, which is why accuracy alone can be misleading when the classes aren't balanced. Recall matters more here, since a missed malignant case is a false negative.
