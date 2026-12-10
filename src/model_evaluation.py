# This file test the models on the test data and makes the result tables and graphs.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)

def evalucate_models(models, X_test, y_test, setting):
    #Calculate the main metrics for every model on the test data
    rows = []
    for name, model in models.items():
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1] # probability of churn

        rows.append({
            "Model": name,
            "setting": setting,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions),#
            "F1": f1_score(y_test, predictions),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        })

    return pd.DataFrame(rows).round(4)

def save_classification_reports(models, X_test, y_test, path):
    # Save the full precision/recall report of each model in a text file.
   with open(path, "w")as file:
       for name, model in models.items():
           predictions = model.predict(X_test)
           file.write(" ----- " + name + " -----\n" )
           file.write(classification_report(y_test, predictions, target_names =
                                            ["No churn", "Churn"]))
           file.write("\n")

def plot_confusion_matrices(models, X_test,y_test, path):
    # One confusion matrix for each model, side by side for all three models
    fig, axes = plt.subplots(1,3, figsize=(15, 4))
    for ax, (name, model) in zip(axes, models.item()):
        ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test, display_labels=["No churn", "Churn"], cmap="Blues", ax=ax
        )
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_roc_curves(models, x_test, y_test, path):
    # ROC curves of all models in one graphs
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, x_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set_title("ROC Curves (Tuned Models)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_metric_comparision(results, path):
    # Bar chart that compares the metrics of the tuned models
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    results.set_index("Model")[metrics].plot(kind="bar", figsize=(9,5))
    plt.title("Tuned Model comparision on Test Data")
    plt.ylabel("Score")
    plt.ylim(0,1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def plot_feature_importance(tuned_forest, path):
    # Show the 10 most important features of the Random Forest
    best_pipeline = tuned_forest.best_estimator_
    feature_names = best_pipeline.named_steps["prep"].get_feature_names_out()
    importances = best_pipeline.named_steps["model"].feature_importances_

    importance_table = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)

    importance_table.sort_values().plot(kind="barh", figsize=(8,5))
    plt.title("Top 10 Important Features (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


