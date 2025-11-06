import os
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from setuptools.command.rotate import rotate

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.float_format', lambda x: '%.2f' % x)

ANALYSIS_FOLDER = "data_analysis"
os.makedirs(ANALYSIS_FOLDER, exist_ok=True)


def compare_2dfs(df1: pd.DataFrame, df2: pd.DataFrame, used_columns: List[str]):
    columns = [
        "column name", "total_count1", "total_count2", "null_count1", "null_count2",
        "mean1", "mean2", "std1", "std2", "min1", "min2",
        "q11", "q12", "q21", "q22", "q31", "q32", "max1", "max2"
    ]
    res = []
    for column in used_columns:
        count1 = df1[column].count()
        count2 = df2[column].count()
        null_count1 = df1[column].isnull().sum()
        null_count2 = df2[column].isnull().sum()
        mean1 = df1[column].mean()
        mean2 = df2[column].mean()
        std1 = df1[column].std()
        std2 = df2[column].std()
        min1 = df1[column].min()
        min2 = df2[column].min()
        q11 = df1[column].quantile(0.25)
        q12 = df2[column].quantile(0.25)
        q21 = df1[column].quantile(0.5)
        q22 = df2[column].quantile(0.5)
        q31 = df1[column].quantile(0.75)
        q32 = df2[column].quantile(0.75)
        max1 = df1[column].max()
        max2 = df2[column].max()
        res.append([
            column, count1, count2, null_count1, null_count2,
            mean1, mean2, std1, std2, min1, min2,
            q11, q12, q21, q22, q31, q32, max1, max2,
        ])
    results = pd.DataFrame(res, columns=columns)
    results.to_csv(f"{ANALYSIS_FOLDER}/two_csv_data_comparison_results.csv", index=False)
    return results


def draw_2dfs_comparison_results(results_df):
    n_rows, n_cols = 3, 6
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    for idx, row in results_df.iterrows():
        data1 = row[["mean1", "std1", "min1", "q11", "q21", "q31", "max1"]]  # "total_count1", "null_count1",
        data2 = row[["mean2", "std2", "min2", "q12", "q22", "q32", "max2"]]  # "total_count2", "null_count2",
        x = ["mean", "std", "min", "Q1", "Q2", "Q3", "max"]
        ax = axs[idx // n_cols, idx % n_cols]
        ax.plot(x, data1, label=f"df1")
        ax.plot(x, data2, label=f"df2")
        ax.tick_params(axis='x', labelrotation=90)
        ax.legend()
        ax.set_title(f"{row['column name']}")
    plt.suptitle("comparison results of different columns from two different data sets")
    plt.subplots_adjust(wspace=0.4, hspace=0.4)
    plt.show()


# read raw house data
house_data = pd.read_csv("data/kc_house_data.csv")
future_house_data = pd.read_csv("data/future_unseen_examples.csv")

"""
1. compare the distribution of house data and unseen examples
Make sure they have similar distributions. 
If the distributions are quite different, we need to clean the raw house data.
According to the results, I think we need to clean data.
"""
used_columns = list(house_data.columns)
used_columns.remove("id")
used_columns.remove("date")
used_columns.remove("price")
results = compare_2dfs(house_data, future_house_data, used_columns)
draw_2dfs_comparison_results(results)

"""
2. clean the raw house data
IQR method is adopt here.
    a. calculate the 25% percentile and treat it as Q1
    b. calculate the 75% percentile and treat it as Q3
    c. calculate IQR = Q3 - Q1
    d. calculate lower bound (Q1 - 1.5 * IQR) and upper bound (Q3 + 1.5 * IQR)
    e. filter data
"""


def clean_data_by_IQR(df, used_columns):
    df_ = df[used_columns]
    Q1 = df_.quantile(0.25)
    Q3 = df_.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_filtered = df_[~((df_ < lower_bound) | (df_ > upper_bound)).any(axis=1)]
    return df_filtered


new_used_columns = list(house_data.columns)
new_used_columns.remove("id")
new_used_columns.remove("date")
house_data_filtered = clean_data_by_IQR(house_data, new_used_columns)
house_data_filtered.to_csv("data/cleaned_kc_house_data.csv", index=False)
print(house_data.shape, house_data_filtered.shape)
