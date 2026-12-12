# Run this file to run the whole project.
# (load -> clean -> split -> train -> tune -> evaluate )

import os
import pandas as pd

from src.data_preparation import load_data, clean_data, RAW_PATH, CLEAN_PATH
from src.preprocessing import split_data
from src.model_training import train_default_models, tune_models
from src.model_evaluation import (evaluate_models, save_classification_reports,
                                  plot_confusion_matrices, plot_roc_curves,
                                  plot_metric_comparison, plot_feature_importance,
                                  check_fairness)

def main():
    # Create the folders needed to save the result
    for folder in ["data/processed", "graphs", "results"]:
        os.makedirs(folder, exist_ok=True)

    # 1. Load the dataset and clean the data
    df = load_data(RAW_PATH)
    print("Raw data shape", df.shape)
    df = clean_data(df)
    df.to_csv(CLEAN_PATH, index=False)
    print("Cleaned data saved to", CLEAN_PATH)

    # 2. spilit the data into training  and testing sets
    X_train, X_test, y_train, y_test = split_data(df)
    print("Train size:", X_train.shape[0], " Test size:", X_test.shape[0])
    print("Churn rate in train: %3f, in test: %.3f" %(y_train.mean(), y_test.mean()))

    # 3. Train the models with default settings
    print("\nTraining default models...")
    default_models = train_default_models(X_train, y_train)

    # 4. Find the best model setting using GridSearchCV
    print("\nTuning models (this can take a few minutes)...")
    tuned_models = tune_models(X_train, y_train)

    # 5. Check how the default and tuned models perform on test data
    default_results = evaluate_models(default_models, X_test, y_test, "Default")
    tuned_results = evaluate_models(tuned_models, X_test, y_test, "Tuned")
    all_results = pd.concat([default_results, tuned_results], ignore_index=True)

    print("\nTest results:")
    print(all_results.to_string(index=False))

    # If a model always predict "No churn", it gets this accuracy.
    # It helps us see that accuracy alone is not enough for imbalanced data.
    # This helps us compare the models with a simple baseline
    print("\nBaseline accuracy (always predict No churn): %.4f" %(1 - y_test.mean()))

    # Find the best tuned model using the F1 score (the same score we used for tuning)
    best_row = tuned_results.loc[tuned_results["F1"].idxmax()]
    print("Best tuned model (highest F1): %s (F1 = %.4f, ROC-AUC = %.4f)" %
          (best_row["Model"], best_row["F1"], best_row["ROC-AUC"]))

    # Find the best tuned model using F1 score (the same score we used for tuning)
    best_row = tuned_results.loc[tuned_results["F1"].idmax()]
    best_name = best_row["Model"]
    print("Best tuned model (highest F1): %s (F1 = %.4f, ROC-AUC = %.4f)" %
          (best_name, best_row["F1"], best_row["ROC-AUC"]))

    # 6. Save the model results and evaluation graphs
    all_results.to_csv("results/model_results.csv", index=False)
    save_classification_reports(tuned_models, X_test, y_test,
                                "results/classification_reports_tuned.txt")

    # Save the best setting found for each tuned model
    best_setting = pd.DataFrame(
        [{"Model": name, "Best setting":str(search.best_params_), "Best CV F1": round(search.best_score_, 4)}
         for name, search in tuned_models.items()]
    )

    best_setting.to_csv("results/best_hyperparameter.csv", index=False)

    # Create and save graphs to compare the model performance
    plot_confusion_matrices(tuned_models, X_test, y_test, "graphs/confusion_matrices.png")
    plot_roc_curves(tuned_models, X_test, y_test, "graphs/roc_curves.png")
    plot_metric_comparison(tuned_results, "graphs/model_comparision.png")
    plot_feature_importance(tuned_models["Random Forest"], "graphs/rf_feature_importance.png",
                            "results/rf_feature_importance.csv")

    # 7. Fairness check: does the best model work quality well for different groups?
    print("\nFairness check for", best_name, "(test data):")
    check_fairness(tuned_models[best_name], X_test, y_test, ["gender", "SeniorCitizen"], "results/fairness_check.csv")

    print("\nResults saved in the results/ and graphs/ folders.")

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print("Error:", error)