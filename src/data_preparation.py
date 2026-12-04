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

def clean_data(df):
    # Work on copy so the raw data is never changed
    df = df.copy()

    #Check for duplicate rows and remove them if there are any
    print("Duplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates()

    #CustomerID is only an ID number, it does not help to predict churn
    df = df.drop(columns=["customerID"])

    #TotalCharges is read as text because 11 rows contain a balank space
    #errors="coerce" turns those blanks into NaN
    df["TotalCharges"] = pd.to_numeric(df["Totalcharges"], errors="coerce")

    # Find the rows where TotalCharges is missing, and the customers who just joined (tenure = 0)
    missing_total = df["TotalCharges"].isna()
    new_customers = df["tenure"] == 0
    print("Rows with missing TotalCharges:", missing_total.sum())
    print("Missing TotalCharges rows with tenure = 0:", (missing_total & new_customers).sum())

    # A new customer has not paid anything yet, so TotalCharges = 0 is correct for them
    df.loc[missing_total & new_customers, "TotalCharges"] = 0


