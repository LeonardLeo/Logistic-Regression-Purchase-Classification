# Logistic Regression

Predicting whether a customer will purchase a product based on their age and estimated salary. The project uses logistic regression to separate the two purchase classes and visualise the resulting decision boundary.

## Data and evaluation

The `Social_Network_Ads.csv` dataset contains 400 observations, split into 300 training and 100 test records. The target is `Purchased` (0 or 1).

Logistic regression with standardised numerical features.

The script reports accuracy, error rate, class-0 precision and recall, and ten-fold cross-validation accuracy. Training and test decision regions are plotted with Matplotlib.

## Usage

```bash
python -m pip install numpy pandas matplotlib scikit-learn
cd "logistic regression"
python "Logistic Regression.py"
```

*June 2022 | Machine learning fundamentals. The historical code standardises features before the split, so its evaluation is exploratory rather than an independent performance estimate.*
