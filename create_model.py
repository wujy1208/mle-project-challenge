import json
import pathlib
import pickle
import random
import numpy as np
import pandas
import pandas as pd
from typing import List
from typing import Tuple
from sklearn import model_selection
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
random.seed(42)

SALES_PATH = "data/kc_house_data.csv"  # path to CSV with home sale data
SALES_PATH = "data/cleaned_kc_house_data.csv"  # task 4
DEMOGRAPHICS_PATH = "data/zipcode_demographics.csv"  # path to CSV with demographics
# List of columns (subset) that will be taken from home sale data
SALES_COLUMN_SELECTION = [
    'price', 'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors',
    'sqft_above', 'sqft_basement', 'zipcode'
]
OUTPUT_DIR = "model"  # Directory where output artifacts will be saved


def load_data(
        sales_path: str, demographics_path: str, sales_column_selection: List[str]
) -> Tuple[pandas.DataFrame, pandas.Series]:
    """Load the target and feature data by merging sales and demographics.

    Args:
        sales_path: path to CSV file with home sale data
        demographics_path: path to CSV file with home sale data
        sales_column_selection: list of columns from sales data to be used as
            features

    Returns:
        Tuple containg with two elements: a DataFrame and a Series of the same
        length.  The DataFrame contains features for machine learning, the
        series contains the target variable (home sale price).

    """
    data = pandas.read_csv(sales_path,
                           usecols=sales_column_selection,
                           dtype={'zipcode': str})
    demographics = pandas.read_csv(demographics_path,
                                   dtype={'zipcode': str})

    merged_data = data.merge(demographics, how="left",
                             on="zipcode").drop(columns="zipcode")
    # Remove the target variable from the dataframe, features will remain
    y = merged_data.pop('price')
    x = merged_data

    return x, y


def calc_metrics(y_pred, y_true, flag):
    """
    ----------------------
    --------task 3--------
    ----------------------
    """
    mae = mean_absolute_error(y_pred, y_true)
    mse = mean_squared_error(y_pred, y_true)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_pred, y_true)

    print(f"[{flag.upper()}]MAE: {mae}; MSE: {mse}; RMSE: {rmse}; R2: {r2}")
    if r2 > 0.8:
        print(f"excellent model fitting on {flag.upper()} data")
    elif r2 > 0.6:
        print(f"good model fitting on {flag.upper()} data")
    else:
        print(f"average model fitting on {flag.upper()} data")
    print()


def cross_val(x, y, k_fold=5):
    """
    ----------------------
    --------task 3--------
    ----------------------
    """
    # shuffle data
    idxs = list(range(len(x)))
    random.shuffle(idxs)
    x = x.iloc[idxs]
    y = y.iloc[idxs]

    test_ratio = 0.2
    total_count = len(x)
    test_count = int(total_count * test_ratio)

    for k in range(k_fold):
        print("[CROSS VALIDATION]k fold: ", k)
        test_start = k * test_count
        test_end = min((k + 1) * test_count, total_count)

        x_test = x[test_start:test_end]
        y_test = y[test_start:test_end]

        x_train = pd.concat([x[0: test_start], x[test_end:]])
        y_train = pd.concat([y[0: test_start], y[test_end:]])

        model = pipeline.make_pipeline(
            # preprocessing.RobustScaler(),
            preprocessing.StandardScaler(),
            neighbors.KNeighborsRegressor(),
        )
        model.fit(x_train, y_train)
        y_train_pred = model.predict(x_train)
        y_test_pred = model.predict(x_test)

        calc_metrics(y_train_pred, y_train, "train")
        calc_metrics(y_test_pred, y_test, "test")


def main():
    """Load data, train model, and export artifacts."""
    x, y = load_data(SALES_PATH, DEMOGRAPHICS_PATH, SALES_COLUMN_SELECTION)
    #y = np.log(y)  # task 4
    x_train, _x_test, y_train, _y_test = model_selection.train_test_split(
        x, y, random_state=43)

    model = pipeline.make_pipeline(
        # preprocessing.RobustScaler(),
        preprocessing.StandardScaler(),  # task 4
        neighbors.KNeighborsRegressor(),
    ).fit(x_train, y_train)

    output_dir = pathlib.Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)

    # Output model artifacts: pickled model and JSON list of features
    pickle.dump(model, open(output_dir / "model.pkl", 'wb'))
    json.dump(list(x_train.columns),
              open(output_dir / "model_features.json", 'w'))

    """
    ----------------------
    --------task 3--------
    ----------------------
    """
    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(_x_test)

    calc_metrics(y_train_pred, y_train, "train")
    calc_metrics(y_test_pred, _y_test, "test")

    cross_val(x, y, k_fold=5)


if __name__ == "__main__":
    """
    Task List
    1. deploy model as endpoint and receive JSON POST data
        a. inputs should be columns in data/future_unseen_examples.csv, add demographic data on the backend
        b. outputs should be a JSON with prediction from the model, including metadata if necessary
        c. design solution that allows scaling up or down of the API resources without stopping the service
        d. deploy new versions of the model without stopping the service
        e. create a new API to receive required features and get the prediction (bonus)
    2. create test script to demonstrate the endpoint's behavior
    3. start with create_model.py 
        a. evaluate the performance 
        b. figure out the model generalization
        c. has the model fit the dataset
    4. improve model performance. Focus on the understanding of data science concepts and 
    the ability to explain our made decisions
    5. use docker to containerize and deploy the model (optional but recommended)
    """
    main()
