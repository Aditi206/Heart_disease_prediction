# Heart Disease Prediction using Machine Learning

## Overview

This project focuses on predicting heart disease outcomes using Machine Learning techniques and the PyCaret library. The notebook performs data preprocessing, model building, evaluation, and prediction using a heart disease dataset.

The goal of the project is to automate the machine learning workflow for heart disease prediction and compare different classification models to identify the best-performing algorithm.

---

# Technologies Used

* Python
* Pandas
* NumPy
* PyCaret
* Scikit-learn
* Jupyter Notebook

---

# Project Workflow

## 1. Data Loading

The dataset is loaded using Pandas.

```python
dataset = pd.read_csv('heart_prediction.csv')
```

---

## 2. Data Preprocessing

The project includes:

* Data cleaning
* Missing value checking
* Data encoding
* Outlier handling
* Feature scaling
* Data imbalance handling

---

## 3. Train-Test Split

The dataset is split into:

* Training data
* Unseen test data

```python
data = dataset.sample(frac=0.8, random_state=90)
data_unseen = dataset.drop(data.index)
```

---

## 4. Model Building using PyCaret

PyCaret is used to automate the machine learning workflow.

```python
from pycaret.classification import *
```

The setup configuration initializes the environment:

```python
build_reg = setup(data=data, target='DEATH_EVENT', session_id=125)
```

---

## 5. Model Comparison

Different classification models are compared automatically using:

```python
compare_models()
```

---

## 6. Random Forest Model

A Random Forest classifier is created and evaluated.

```python
rf = create_model('rf')
```

---

## 7. Model Evaluation

The model performance is evaluated using PyCaret’s evaluation tools.

```python
evaluate_model(rf)
```

---

## 8. Prediction

Predictions are generated for both training and unseen datasets.

```python
predict_model(rf)
```

```python
unseen_predict = predict_model(rf, data=data_unseen)
```

---

# Features

* Automated Machine Learning workflow
* Model comparison using PyCaret
* Random Forest classification
* Data preprocessing pipeline
* Prediction on unseen data
* Easy-to-use notebook implementation

---

# Dataset

The project uses a heart disease dataset containing patient health-related attributes to predict heart disease outcomes.

Target Column:

* `DEATH_EVENT`

---

# How to Run the Project

## 1. Clone the Repository

```bash
git clone <repository-link>
```

---

## 2. Install Dependencies

```bash
pip install numpy pandas pycaret
```

---

## 3. Run the Notebook

Open the notebook using Jupyter Notebook or Google Colab:

```bash
jupyter notebook
```

---

# Future Improvements

* Hyperparameter tuning
* Model deployment using Flask/Streamlit
* Deep Learning implementation
* Feature engineering improvements
* Visualization dashboard

---

