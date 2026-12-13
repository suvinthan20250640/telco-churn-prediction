# This file splits the data and prepares the columns for machine learning

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# These are the number columns. All the other feature columns are categories.
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]

def split_data(df):
    # X = input features. y = target (Churn)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Split the data into 80% training and 20% testing
    # stratify=y keeps the same churn percentage in both train and test.
    # random_state=42 gives the same split every time we run the code
    X_train, X_test, y_train, y_test = train_test_split(
         X, y, test_size=0.2, stratify=y, random_state= 42
    )
    return X_train, X_test, y_train, y_test

def make_preprocessor(X, scale):
    # All columns that are not numeric are categorical (Get the categorical columns)
    categorical_columns = [col for col in X.columns if col not in NUMERIC_COLUMNS]

    # KNN and Logistic Regression need scaling, Random Forest does not need scaling.
    # So scale=True is used for KNN/LR and scale=False for Random Forest.
    if scale:
        number_step = StandardScaler()
    else:
        number_step = "passthrough"

    # Convert categorical values into numerical values
    # (handle_unknown="ignore") , avoids an error if a new category appears in the test data.
    preprocessor = ColumnTransformer([
        ("num", number_step, NUMERIC_COLUMNS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ])
    return preprocessor





