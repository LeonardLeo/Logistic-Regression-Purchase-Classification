# Logistic Regression for Purchase Classification

This June 2022 exercise was part of my introduction to supervised machine learning. I used logistic regression to classify whether a customer purchased a product, using age and estimated salary.

## Dataset

The included `Social_Network_Ads.csv` contains 400 observations. The model uses two inputs, `Age` and `EstimatedSalary`, to predict the binary `Purchased` field (0 = no, 1 = yes). User ID and gender are not used as model features.

## Implementation

The model is fitted with scikit-learn's `LogisticRegression`. The two numerical inputs are standardised, and the fitted classifier is used to draw decision regions for the training and test samples.

The original workflow includes a 75/25 training and test split, a confusion matrix, accuracy and error rate calculations, ten-fold cross-validation on the training subset, and visualisation of the decision regions.

## Run the original exercise

Install the dependencies, then run the script from the directory containing the CSV:

```bash
python -m pip install numpy pandas matplotlib scikit-learn
cd "logistic regression"
python "Logistic Regression.py"
```

The scripts print evaluation results and open Matplotlib figures.

## Learning notes

The original 2022 implementation is retained as a record of my early work. It fits the scaler before splitting the data, which allows information from the test set into preprocessing. The printed recall and precision refer to class 0, rather than the purchase class (1). For a stricter evaluation, scaling should be fitted within each training fold and the class used for each metric should be explicit.

The dataset is used as a small educational example; its original provenance and licence have not been verified.
