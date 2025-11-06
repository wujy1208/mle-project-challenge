# Overview

This project fulfills the requirements specified
in [ML_Project_Challenge_Instructions.pdf](ML_Project_Challenge_Instructions.pdf). It implements a complete end-to-end
machine learning workflow — including data cleaning, model training and evaluation, REST API deployment, online model
updates, and scaling considerations.

# RUNNING

The codes are tested on Mac. It should run on linux successfully. Windows is not recommended.

## Create Model

```shell
python create_model.py
```

## Using Docker (recommended)

Ensure Docker is installed on your system.

```shell
sh docker_deploy.sh
```

This script builds and runs the container, exposing the REST API on port 6000.

## Using Anaconda/Miniconda

Ensure Anaconda or Miniconda is installed, then execute:

```shell
conda env create -f conda_environment.yml # create env

conda activate housing # activate env

python create_model.py # create model

python deployment_service.py # start api service

pytest test_deployment_service.py # test api service and model updates
```

# Project Structure

**[data](data):** Contains raw and cleaned datasets,
including [cleaned_kc_house_data.csv](data/cleaned_kc_house_data.csv)

**[data_analysis](data_analysis):** Generated plots and comparison results from [data_analysis.py](data_analysis.py)

**[model](model):** Default directory for trained model
artifacts ([model.pkl](model%2Fmodel.pkl), [model_features.json](model%2Fmodel_features.json))

**[model_seed_42](model_seed_42), [model_seed_43](model_seed_43):** Alternative model versions trained with different
random seeds.

**[results](results):** Visual results and figures referenced in this document.

**[conda_environment.yml:](conda_environment.yml)** Environment specification for reproducibility.

**[create_model.py:](create_model.py)** Model training pipeline with evaluation, cross-validation, and performance
analysis **(Requirement 3)**

**[data_analysis.py:](data_analysis.py)** Scripts for data distribution analysis and performance improvement **(
Requirement 4)**

**[deployment_service.py:](deployment_service.py)** Flask REST API for model inference **(Requirement 1, including bonus
endpoint)**

**[docker_deploy.sh:](docker_deploy.sh)** Docker build and run script.

**[dockerfile:](dockerfile)** Docker build specification **(Recommendation 1)**

**[test_deployment_service.py:](test_deployment_service.py)** Unit tests demonstrating API inference, feature-based
inference, and live model reloading **(Requirement 2)**
![img.png](results/unittest_results.png)

# Auto-Scaling API Resources (Requirement 1)

Auto-scaling ensures the API remains responsive under varying workloads. Two primary strategies can be applied:

1. **Horizontal Scaling**
   Increases or decreases the number of running instances (e.g., Kubernetes Pods, AWS EC2 instances) based on metrics
   such as CPU utilization or request latency.
   This approach suits stateless services like this Flask API and allows elastic scaling without downtime.
2. **Vertical Scaling**
   Adjusts the resources of a single instance (CPU, memory). While simpler, it can involve short restarts and is better
   suited to stateful workloads.

## Key Steps

1. **Enable Monitoring and Metrics Collection.**
   Use Prometheus or cloud-native tools (e.g., AWS CloudWatch) to track CPU, latency, QPS, and error rates.

2. **Configure Scaling Policies.**
   Define threshold-based rules — for example, trigger scale-out when CPU > 70% in Kubernetes HPA, or implementing
   granular control using custom metrics ( e.g., requests per second).

3. **Set Cool-Down Periods.**
   Use stabilization windows (e.g., stabilizationWindowSeconds in Kubernetes) to avoid oscillations.

4. **Optimize Costs.**
   Combine scheduled scaling, spot instances, and scale-to-zero during idle hours.

# Model Online Updates

The API employs the `watchdog` framework to monitor the `model/` directory.
Whenever `model.pkl` or `model_features.json` changes, the updated model is reloaded into memory automatically —
allowing hot-swapping without stopping the service.

While reloading introduces a brief (~1 s) window where predictions could use the previous model, this can be mitigated
through coordinated updates or by adopting blue-green or rolling deployments in production (e.g., via Kubernetes).

# Model Fitness and Generalization (Requirement 3)

## Evaluation Results

**After training the model, we we obtained the following performance metrics:**
![img_1.png](results/evaluation_results.png)
**The model fits very well on the training data and generalizes effectively on test data.**

**A 5-fold cross-validation confirms the same trend:**

![img_2.png](results/cross_validation_results.png)
**Despite slight overfitting on the training set, the model demonstrates good generalization to unseen data.**

# Improve Model Performance

Several experiments were conducted to enhance predictive performance.
The main metric is `R²`, where:

1. `R²` > 0.8 → Excellent fit
2. 0.6 < `R²` ≤ 0.8 → Good fit
3. `R²` ≤ 0.6 → Average fit

![img.png](results/improve_performance_exps.png)

**Key Findings**

1. Achieved excellent fit on the training set and good generalization on test data.
2. Further hyperparameter tuning could be automated via Optuna.
3. Exploring advanced algorithms or regularization may yield additional improvements, though not essential for this
   challenge.

## Experimental Progress and Findings

Detailed implementation is in [data_analysis.py](data_analysis.py).

### Data Distribution Comparison

Machine learning performance heavily depends on data quality and distribution. We
compared [kc_house_data.csv](data/kc_house_data.csv) and [future_unseen_examples.csv](data/future_unseen_examples.csv)
across key statistics (mean, std, min, Q1, Q2, Q3 and max). For each subplot, the title is column name, and
df1 is the data from [kc_house_data.csv](data/kc_house_data.csv), df2 is the data
from [future_unseen_examples.csv](data/future_unseen_examples.csv)
![two_csv_data_comparison_results.png](data_analysis/two_csv_data_comparison_results.png)

Some discrepancies, particularly in maximum values, indicated outliers and noisy records in the training data.

### Data Cleaning

The IQR (Interquartile Range) method was applied to remove outliers and
generate [cleaned_kc_house_data.csv](data/cleaned_kc_house_data.csv).

### Model Optimization

Standardization via StandardScaler improved consistency across features.

Applying a logarithmic transformation to the target variable (price) reduced its dynamic range and improved model
stability.

Future enhancements could include feature correlation analysis, feature engineering, hyperparameters searching by
optuna framework, or regularization (e.g., L2).

# Conclusion

This project demonstrates a full machine learning engineering lifecycle:

1. Data analysis and cleaning
2. Model training, evaluation, and validation
3. RESTful API deployment with automated hot-swapping
4. Scalable architecture supporting future growth

The final solution achieves strong predictive performance and operational reliability, aligning with modern MLOps best
practices.

