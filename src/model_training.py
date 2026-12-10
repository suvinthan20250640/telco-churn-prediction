# This file builds three models and finds their best settings using GridSearchCV.

from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.preprocessing import make_preprocessor

def build_models(X_train):
    # A Pipeline joins preprocessing and the model together.
    # when we do cross validation, the scaler is fitted only on the training part of each fold,
    # so there is no data leakage
    knn = Pipeline([
        ("prep", make_preprocessor(X_train, scale=True)),
        ("model", KNeighborsClassifier()),
    ])
    logistic = Pipeline([
        ("prep", make_preprocessor(X_train, scale=True)),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    forest = Pipeline([
        ("prep", make_preprocessor(X_train, scale=False)),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    return {"KNN": knn, "Logistic Regression": logistic, "Random Forest": forest}

# Setting to test for each model ("model__" refers to the model setting)
PARAM_GRIDS = {
    "KNN" : {
        "model__n_neighbors": [3,5,7,9,11,15,21,31,41],
        "model__weights": ["uniform", "distance"],
        "model__p": [1,2], # 1 = Manhattan distance, 2 = Eculidean distance
    },
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [1,5],
        "model__class_weight": [None, "balanced"],
    },
}

def train_default_models(X_train, y_train):
    # Setting 1: Train the models using their default setting (no tuning)
    models = build_models(X_train)
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models

def tune_models(X_train, y_train):
    # Find the best model setting using 5- fold cross validation
    # Only training data is used for tuning
    # F1 score is used because the churn data is imbalanced
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = train_default_models(X_train, y_train)
    tuned_models = {}

    for name, model in models.items():
        print("Tuning", name, "...")
        search = GridSearchCV(model, PARAM_GRIDS[name], cv=cv, scoring="f1", n_jobs=-1)
        search.fit(X_train, y_train)
        print("  Best setting:", search.best_params_)
        print("  Best cross-validation F1:", round(search.best_score_, 4))
        tuned_models[name] = search

    return tuned_models


