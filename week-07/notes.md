# Week 07 - Regularization
Date: `03-11-2026`

## Overview

This week was about regularization. We started with bias and variance and how the expected error of a model breaks down into bias², variance and noise. From there we looked at the bias-variance trade-off, how overfitting shows up when we compare train and test loss, and what causes it (the model, the data, or both). We finished with the treatments for overfitting, mainly regularization, and went through how Ridge, Lasso and Elastic Net change the loss function.

## Key Concepts

**Error:** actual value - prediction. It's how far a prediction is from the actual value.

**Bias:** how much the predictions deviate from the actual value.

**Variance:** how much the predictions vary from each other for the same input. When variance is low, the predictions are almost always near their average.

**Expected error** (a very important result):

$$\text{Expected error} = \text{Bias}^2 + \text{Variance} + \text{Random noise}$$

The random noise part can't be removed by any model, so the goal of ML training is to find a model with low bias and low variance.

**Overfitting:** the model tries to memorize the data points instead of learning from them. It does well on the training data and badly on unseen data. The main root cause is high variance.

**Regularization:** restricting the model so it can't approximate arbitrary patterns in the data.

## What I Learnt

### Bias and variance

The classic way to picture this is a bullseye. The center is the actual value and each dot is a prediction.

![Four bullseye targets in a 2 by 2 grid. Columns are low variance and high variance, rows are low bias and high bias. A, low bias and low variance: the dots sit tightly in the center. B, low bias and high variance: the dots are spread all over the target but centered around the bullseye. C, high bias and high variance: the dots are spread out and all off towards the top right. D, high bias and low variance: the dots are tightly grouped but off center, towards the bottom left.](assets/bias-variance-bullseye.svg)

- **A:** low bias, low variance. This is what we want.
- **B:** low bias, high variance. Right on average, but individual predictions are all over the place.
- **C:** high bias, high variance. Off target and scattered.
- **D:** high bias, low variance. Consistent, but consistently wrong.

### Bias-variance trade-off

When model complexity increases, bias² keeps going down and variance keeps going up. So the total error goes down at first, reaches a minimum at the optimal model complexity, and then starts going up again.

![Line chart with Model Complexity on the x-axis and Error on the y-axis. The blue Bias² curve starts high and falls quickly towards zero. The green Variance curve starts near zero and rises sharply. A flat dashed grey line shows the random noise. The red Total error curve is U-shaped, and a vertical dashed line marks the optimal model complexity at its lowest point. The region to the left is labelled high bias and the region to the right high variance.](assets/bias-variance-tradeoff.svg)

A model that's too simple sits on the left (high bias). A model that's too complex sits on the right (high variance). We're looking for the point in between.

### Model training process

1. Split the data into train and test sets (e.g. Train : Test = 80 : 20).
2. Train the model and track the error (loss), like MSE or MAE, on both sets over the training iterations.

![Line chart with Training iterations on the x-axis and Error (Loss), MSE or MAE, on the y-axis. The blue Train loss curve drops quickly and flattens out at a low value. The green Test loss (ideal) curve follows the same shape just slightly above it. The red Test loss (overfitting) curve drops at first, then turns and rises well above the other two.](assets/train-test-loss.svg)

The train loss starts high and drops quickly. In the ideal scenario the test loss follows the same shape and stays only slightly higher than the train loss. When the model overfits, the test loss ends up much higher than the train loss, because the model memorized the training points instead of learning the pattern.

The same thing in terms of the fitted curve:

![Two scatter plots of the same data points. On the left, labelled Optimal fit, a smooth green curve follows the general trend of the points without touching all of them. On the right, labelled Overfitting, a wiggly red curve bends to pass through every single point, dipping sharply between some of them.](assets/optimal-fit-vs-overfitting.svg)

The optimal curve follows the overall trend. The overfitted curve passes through every point, including the noise, so it will predict badly on new data.

### Causes of overfitting

The main root cause is high variance. The causes can be model related or data related.

#### Model related causes

- High degrees of freedom of the model (the model is complex)
- Model parameters (weights / beta values) are high in range

Both of these determine the degrees of freedom of the function.

Different models allow different amounts of freedom:

- **Linear Regression:** linear relationship (a line)
- **Polynomial Regression:** non-linear relationship (a polynomial shape)
- **Random Forest:** can map pretty much any arbitrary relationship

Even in linear regression, the more terms we add, the more parameters the model can adjust:

$$y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \beta_3 X_3 + \dots$$

With lots of parameters to tune, the model has more freedom to bend itself around the training data, and this causes overfitting.

#### Data related causes

**Higher number of features**

- Check if features are redundant, for example if two of them represent the same quality.

**Low training data**

- The number of data points should at least be higher than the number of features.
- Data augmentation can help here.
- For clinical data, augmentation can be a problem. In that case we can adjust the train-test split to something like 95 : 5. Once all the training, evaluation and tuning is done, we train again on 100% of the data with those parameters and deploy that model for inference, since wasting even one data point isn't good.

With real world data we'll often have to use regularization techniques to get good model accuracy scores.

### Treatments for overfitting

1. **Model related:** constrain the model to a simpler version
   - Use a simpler model
   - Introduce regularization techniques
2. **Data related**
   - Feature selection techniques
   - Data augmentation

### Regularization

Regularization restricts the model so that it can't approximate arbitrary patterns. Techniques:

- L1 Regularization (Lasso)
- L2 Regularization (Ridge)
- Combining L1 and L2 (Elastic Net)
- Dropout (randomly switching off neurons during training)
- DropConnect (randomly dropping individual weights during training)

#### Starting point: OLS

The errors are turned into a loss function (MSE, MAE, RMSE). Plain linear regression uses OLS (Ordinary Least Squares), which minimizes the squared errors:

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

where

$$\hat{y}_i = \beta_0 + \beta_1 X_{i1} + \beta_2 X_{i2} + \dots$$

ML training is an optimization problem. The objective here is to minimize the error and find the optimum betas.

#### Ridge Regression (L2)

In Ridge regression we add a penalty to the error, $\lambda$ times the sum of the squared betas, and minimize the whole objective function:

$$\sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{p} \beta_j^2$$

Breaking it down:

- **Residual Sum of Squares (RSS):** $\sum_{i=1}^{n} (y_i - \hat{y}_i)^2$. This measures how well the model fits the training data, by adding up the squared errors between the actual values $y_i$ and the predictions $\hat{y}_i$. It's the same as MSE without dividing by $n$, which only rescales $\lambda$.
- **L2 penalty term:** $\lambda \sum_{j=1}^{p} \beta_j^2$ (also written $\lambda \lVert \beta \rVert_2^2$). The sum of the squared coefficients. It penalizes large weights, so the model can't rely too heavily on any single feature. The sum starts at $j = 1$, so the intercept $\beta_0$ isn't penalized.
- **Tuning parameter ($\lambda$ or $\alpha$):** a hyperparameter that controls how strong the penalty is.
  - If $\lambda = 0$, the function reduces to standard OLS.
  - As $\lambda$ increases, the penalty gets stronger and the coefficients shrink closer to zero (but they never reach exactly zero).

Why this helps with overfitting: large betas are what let the function swing sharply and chase noise in the training data (the second model related cause above). With the penalty, a big coefficient is only worth keeping if it reduces the RSS by more than it adds to the penalty. The result is a smoother model with lower variance, at the cost of a bit more bias, which is the trade-off from earlier.

In scikit-learn, $\lambda$ is the `alpha` parameter (e.g. `Ridge(alpha=1.0)`). That's the value we tune with grid search cross-validation, like the 0.1, 0.01, 0.001 example from last week.

#### Lasso Regression (L1)

If the penalty term uses the squares of the betas, it's Ridge. If it uses their magnitudes (absolute values), we call it Lasso:

$$\sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{p} \lvert \beta_j \rvert$$

Unlike Ridge, Lasso can push some coefficients all the way to zero, which effectively removes those features from the model. So it also works as a kind of feature selection.

#### Elastic Net

Elastic Net combines all three: the error term, the L2 penalty and the L1 penalty.

$$\sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} \beta_j^2 + \gamma \sum_{j=1}^{p} \lvert \beta_j \rvert$$

Here $\alpha$ controls the L2 (Ridge) part and $\gamma$ controls the L1 (Lasso) part. scikit-learn's `ElasticNet` writes it a bit differently, with one `alpha` for the overall strength and an `l1_ratio` for the mix between L1 and L2.
