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

# Hyperparameter values to try for each model ("model__" means a setting of the model step)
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
