import json
import shutil
import time
import pandas as pd
import requests


def get_required_feats_data():
    data = pd.read_csv("data/future_unseen_examples.csv",
                       usecols=['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors',
                                'sqft_above', 'sqft_basement', 'zipcode'],
                       dtype={'zipcode': str})
    demographics = pd.read_csv("data/zipcode_demographics.csv",
                               dtype={'zipcode': str})

    merged_data = data.merge(demographics, how="left", on="zipcode").drop(columns="zipcode").iloc[0]
    with open("model/model_features.json", "r") as f:
        feat_columns = json.load(f)
    mock_feats_data = json.dumps(merged_data[feat_columns].to_dict())
    print(f"mock_feats_data: {mock_feats_data}")
    return mock_feats_data


def test_model_inference():
    data = pd.read_csv("data/future_unseen_examples.csv").iloc[0]
    mock_data_dict = json.dumps(data.to_dict())
    print(f"\ninputs: {mock_data_dict}")
    url = "http://127.0.0.1:6000/model_inference"
    response = requests.post(url, data=mock_data_dict, headers={"Content-Type": "application/json"})
    response.raise_for_status()
    print(f"outputs: {response.json()}")


def test_model_inference_with_required_feats():
    mock_inputs = get_required_feats_data()
    url = "http://127.0.0.1:6000/model_inference_with_required_feats"
    response = requests.post(url, data=mock_inputs, headers={"Content-Type": "application/json"})
    # response.raise_for_status()
    print(f"outputs: {response.json()}")


def test_model_updates():
    """
    test locally because we use shutil.copy to change the model weight and feature names.
    It could only copy files locally.
    """
    url = "http://127.0.0.1:6000/model_inference_with_required_feats"
    mock_inputs = get_required_feats_data()

    # initial model weights and features
    shutil.copy("model_seed_42/model.pkl", "model/model.pkl")
    shutil.copy("model_seed_42/model_features.json", "model/model_features.json")
    time.sleep(2)  # wait for model reloading

    response1 = requests.post(url, data=mock_inputs, headers={"Content-Type": "application/json"})
    response1.raise_for_status()
    results1 = response1.json()
    print(f"outputs1: {results1}")
    assert results1["status"].lower() == "success"
    pred1 = results1["results"][0]

    # modify model weight and features
    shutil.copy("model_seed_43/model.pkl", "model/model.pkl")
    shutil.copy("model_seed_43/model_features.json", "model/model_features.json")
    time.sleep(2)  # wait for model reloading

    response2 = requests.post(url, data=mock_inputs, headers={"Content-Type": "application/json"})
    response2.raise_for_status()
    results2 = response2.json()
    print(f"outputs2: {results2}")
    assert results2["status"].lower() == "success"
    pred2 = results2["results"][0]
    # assert the two values are different
    assert abs((pred1 - pred2)) > 1e-5
