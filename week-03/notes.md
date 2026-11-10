# Week 03 - Multiple Linear Regression with Categorical Predictors
Date: `15-09-2026`

## Overview

This week we looked at how to handle categorical features in a regression model, using the Auto MPG dataset again. That led to scaling numerical features, bundling preprocessing and the model into one scikit-learn pipeline, and then exporting the trained model with joblib so it can be served with FastAPI. We also had a first look at Pydantic for typing and input validation.

## Key Concepts

**Categorical predictors:** models only work with numbers, so categories have to be converted before they go into a regression. The standard way is **One Hot Encoding**, where each category gets its own 0/1 column. For example, Male and Female can be represented as 0 and 1.

**Feature scaling:** when numerical features are on very different scales, we standardise them first. Options are mapping them to 0 to 1 (or -1 to +1), or using the z-score. In scikit-learn we use `StandardScaler`.

**Pipelines:** we wrap the preprocessing and the model into one object, so the same preprocessing is applied automatically at training time and at inference time.

**Exporting a model:** a trained scikit-learn model can be saved to a file with `joblib` and loaded again later, for example inside an API.

**Pydantic:** a library for defining types and validating input data. It now has a Pydantic AI library as well.

## What I Learnt

### One Hot Encoding

In the Auto MPG data, `model_year` and `origin` are categorical, so they go through a `OneHotEncoder`. Each category value becomes its own column. In the practical, our 6 predictors turned into 20 columns after preprocessing (4 scaled numerical columns, plus 13 model years and 3 origins as one hot columns).

### Why we scale numerical features

The numerical columns (`displacement`, `horsepower`, `weight`, `acceleration`) are on very different scales. Weight is in the thousands while acceleration is around 10 to 20. With raw values like that, the coefficients can't be compared directly, so features with small numbers like acceleration look unimportant next to the big ones. Models that use regularisation or gradient descent are also sensitive to this.

Standardising with the z-score fixes it by putting every feature on the same scale:

$$z = \frac{x - \mu}{\sigma}$$

`StandardScaler` learns $\mu$ and $\sigma$ from the training data and applies them to whatever data it's given later.

### Full preprocessor and full model pipeline

In the practical we build two pieces:

- A `ColumnTransformer` (the full preprocessor) that applies `StandardScaler` to the numerical columns and `OneHotEncoder` to the categorical ones.
- A `Pipeline` (the full model) that runs that preprocessor and then a `LinearRegression`.

```mermaid
flowchart LR
    subgraph pipeline["Full model (Pipeline)"]
        direction LR
        subgraph pre["Full preprocessor (ColumnTransformer)"]
            direction TB
            N["Numerical columns: StandardScaler"]
            C["Categorical columns: OneHotEncoder"]
        end
        pre --> M["LinearRegression"]
    end

    X["Raw X"] --> pipeline --> Y["Predicted mpg"]

    classDef default fill:#c9dcf5,stroke:#5b7fb5,stroke-width:2px,color:#000;
    classDef preStyle fill:#fff0c7,stroke:#d6a72c,stroke-width:2px,color:#000;
    class N,C preStyle;
```

The reason for doing it this way: once the pipeline is fitted we can run inference on it directly with raw data. Without it, we'd have to repeat the preprocessing steps by hand every time we want to predict on the test data (or on a new request). With the pipeline, `fit` on the training data and `predict` on new data both handle the preprocessing themselves.

### Exporting a scikit-learn model

For classical ML models we use `joblib`. It saves a fitted Python object (here the whole pipeline) to a file, and it handles large NumPy arrays efficiently, which is why scikit-learn models are usually saved with it. It can export other Python objects as well, not just models. A joblib file is loaded back with `joblib.load`, so we should only load files from sources we trust.

Other formats depend on the framework:
- PyTorch: `.pt`
- Keras: `.h5`
- TensorFlow: its own saved model format
- `pickle`, the general Python option that joblib is built around

We covered exporting and loading a model with joblib, and serving it with FastAPI.

### Pydantic

Pydantic is for declaring the types of our data and validating input. When we serve a model, we can describe the request body as a Pydantic model (feature names and types), so bad input gets rejected before it reaches the model. FastAPI uses it for this. We only explored it briefly, so there's more to read up on.

### Practical

Handling categorical predictors on the Auto MPG dataset: [Notebook](notebooks/handling_categorial_predictors.ipynb).
