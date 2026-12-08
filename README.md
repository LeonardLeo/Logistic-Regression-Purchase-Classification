# Logistic Regression

Logistic regression classifies customer purchase decisions using age and estimated salary. The decision boundary illustrates how the two numerical features distinguish the purchase and non-purchase classes.

## Data and evaluation

The included `Social_Network_Ads.csv` contains 400 records. Age and estimated salary are the inputs; `Purchased` is the binary target.

The data is split into 300 training and 100 test observations using a stratified split. Feature scaling is fitted within the model pipeline, including independently in each cross-validation fold. Ten-fold stratified cross-validation uses only the training set. The held-out test set is used to report accuracy, error rate, purchase-class precision and recall, and the confusion matrix.

## Usage

```bash
python -m pip install -r requirements.txt
python "logistic regression/Logistic Regression.py"
```

The scripts print evaluation metrics and display training and test decision regions in the original feature units.

Run `python -m unittest -v` to check the evaluation and plots.
