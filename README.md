# Telco Customer Churn Prediction

This is my CM2604 Machine Learning coursework project (Part 01).

A telecom company wants to know which customers may cancel their service. This is called churn. In this project I use customer details to predict churn. I build three machine learning models and compare them.

## Project objectives

- Explore the dataset and find useful patterns (EDA).
- Clean the data and prepare it for machine learning.
- Build three models: KNN, Logistic Regression and Random Forest.
- Tune the models with hyperparameter tuning.
- Compare the default models and the tuned models.
- Check if the best model works in a similar way for different groups of customers (gender and senior citizens).

## Dataset

- Name: Telco Customer Churn dataset (from Kaggle).
- Size: 7043 customers and 21 columns.
- Target column: `Churn` (Yes or No).
- About 26.5% of the customers churned, so the data is imbalanced.
- Some of the columns are `tenure`, `Contract`, `InternetService`, `PaymentMethod`, `MonthlyCharges` and `TotalCharges`.

The dataset file is already in this repository:
`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The code never changes this raw file. The cleaned data is saved in `data/processed/telco_clean.csv` when `main.py` runs.

## Technologies and Python libraries

- Python
- pandas (data loading and cleaning)
- numpy (installed as a requirement of the other libraries)
- scikit-learn (preprocessing, models, tuning and metrics)
- matplotlib and seaborn (graphs)
- Jupyter Notebook (EDA notebook)

The exact versions are in `requirements.txt`.

## Machine learning models

1. K-Nearest Neighbours (KNN)
2. Logistic Regression
3. Random Forest

## Project folder structure

```
telco-churn-prediction/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   original dataset
│   └── processed/
│       └── telco_clean.csv                        cleaned dataset (made by main.py)
├── notebooks/
│   └── 01_eda.ipynb                               exploratory data analysis
├── src/
│   ├── data_preparation.py                        load and clean the data
│   ├── preprocessing.py                           train/test split, encoding and scaling
│   ├── model_training.py                          build the models and tune them
│   └── model_evaluation.py                        metrics, graphs and fairness check
├── graphs/                                        saved graphs (png files)
├── results/                                       saved result tables
├── main.py                                        runs the whole project
├── requirements.txt                               Python packages
├── README.md
└── SETUP.md                                       setup and run steps
```

## Main steps in the workflow

1. **Load the data.** `main.py` reads the raw csv file. It gives a clear error if the file or an important column is missing.
2. **Clean the data** (`src/data_preparation.py`):
   - Check and remove duplicate rows.
   - Remove `customerID` because it is only an ID number.
   - Fix `TotalCharges`. It is read as text because 11 rows are blank. These customers have `tenure` 0, so the blank values are set to 0. If a blank value is found for a customer with `tenure` more than 0, the code stops with an error.
   - Change `SeniorCitizen` from 0/1 to No/Yes.
   - Change `Churn` from No/Yes to 0/1.
   - Check that no missing values are left.
3. **Split the data** (`src/preprocessing.py`): 80% for training and 20% for testing. The split keeps the same churn percentage in both parts (stratified). The random seed is 42.
4. **Preprocess the columns** (`src/preprocessing.py`):
   - Categorical columns use one-hot encoding.
   - `tenure`, `MonthlyCharges` and `TotalCharges` are scaled with StandardScaler for KNN and Logistic Regression. Random Forest does not use scaling.
   - Preprocessing is inside a scikit-learn Pipeline together with the model. In this way the preprocessing is fitted only on the training data, so there is no data leakage.
5. **Train the default models** (`src/model_training.py`): the three models with their default settings.
6. **Tune the models** (`src/model_training.py`): GridSearchCV with 5-fold stratified cross-validation, using the training data only. The score used for tuning is the F1 score of the churn class.
7. **Test the models** (`src/model_evaluation.py`): both the default models and the tuned models are tested on the test data.
8. **Find the best tuned model** by the highest cross-validation F1 score.
9. **Fairness check:** the best tuned model is checked for gender groups and senior citizen groups.
10. **Save the results and graphs.**

The EDA is done separately in `notebooks/01_eda.ipynb`. It uses the same cleaning function as `main.py`.

## Model evaluation metrics

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrix
- ROC curve
- Classification report (precision, recall and F1 for each class)
- Baseline accuracy (the accuracy if a model always predicts "No churn"). It helps to show that accuracy alone is not enough for imbalanced data.

## How to run the project

You need Python 3.12 or newer. The full steps are in `SETUP.md`. In short, run these commands from the project folder:

```
pip install -r requirements.txt
python main.py
```

To see the EDA, open `notebooks/01_eda.ipynb` in Jupyter Notebook and run all the cells. The notebook must be run from the `notebooks` folder.

The grid search can take a few minutes. The results are the same each time because a fixed random seed (42) is used.

## Where the results and graphs are saved

Files made by `main.py`:

| File | What it contains |
|---|---|
| `data/processed/telco_clean.csv` | cleaned dataset |
| `results/model_results.csv` | test results of the default and tuned models |
| `results/best_hyperparameters.csv` | best settings found by grid search |
| `results/classification_reports_tuned.txt` | classification report of the tuned models |
| `results/rf_feature_importance.csv` | top 15 important features of the Random Forest |
| `results/fairness_check.csv` | fairness check for gender and senior citizens |
| `graphs/confusion_matrices.png` | confusion matrices of the tuned models |
| `graphs/roc_curves.png` | ROC curves of the tuned models |
| `graphs/model_comparison.png` | metric comparison of the tuned models |
| `graphs/rf_feature_importance.png` | top 10 important features of the Random Forest |

Graphs made by the notebook `notebooks/01_eda.ipynb` (saved in `graphs/`):

- `eda_churn_distribution.png`
- `eda_categorical_vs_churn.png`
- `eda_numeric_vs_churn.png`
- `eda_tenure_group_churn.png`
- `eda_correlation_heatmap.png`

The model results are printed in the terminal and saved in `results/model_results.csv` when you run `main.py`.