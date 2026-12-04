# This files loads the raw Telco data and cleans it.

import pandas as pd

RAW_PATH = "data/raw/WA_Fn-Usec_-Telco-Customer-Churn.csv"
CLEAN_PATH = "data/processed/telco_clean.csv"

def load_data(path):
    #Read the csv file. stop with a clear message if the file is missing.
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError("Dataset not found at " + path + ". Run the code from the project folder and put the csv file in data/raw/")

    # Check that the important columns are there
    needed_columns = ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    missing_columns = [col for col in needed_columns if col not in df.columns]

    if len(missing_columns) >0:
        raise ValueError("These columns are missing from the dataset: " + str(missing_columns))

    return df

