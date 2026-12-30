# Customer Churn Prediction Using Artificial Neural Networks (ANN)

## Project Overview

This project implements an Artificial Neural Network (ANN) using TensorFlow and Keras to predict customer churn based on customer demographic information, account details, and subscribed services.

The objective is to identify customers who are likely to discontinue their services using a binary classification model.

The project includes:
- Data cleaning and preprocessing.
- Numerical feature scaling and categorical feature encoding.
- ANN model development using TensorFlow/Keras.
- Model training with Early Stopping.
- Model evaluation using classification metrics.
- Reusable prediction pipeline.
- Input validation and automated testing using pytest.

## Dataset

The project uses the IBM Telco Customer Churn dataset, which contains customer information, subscribed services, account details, and churn status.

- Total records: 7,043
- Original columns: 21
- Target variable: `Churn`
- Classification type: Binary Classification

### Data Preprocessing

The following preprocessing steps were performed:

1. Removed the `customerID` column because it does not contribute meaningful predictive information.
2. Converted `TotalCharges` from string to numeric format.
3. Handled 11 missing `TotalCharges` values by replacing them with `0.0`, as these records belonged to customers with zero tenure.
4. Converted the target variable:
   - `No` → `0`
   - `Yes` → `1`
5. Separated numerical and categorical features.
6. Applied `StandardScaler` to numerical features.
7. Applied `OneHotEncoder` to categorical features.
8. Used a `ColumnTransformer` to combine preprocessing operations.

### Dataset Splitting

The dataset was divided using stratified sampling:

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 70% | 4,930 |
| Validation | 15% | 1,056 |
| Testing | 15% | 1,057 |

The preprocessor was fitted only on the training dataset to prevent data leakage.

After preprocessing, the original 19 input features were transformed into **45 numerical features**.

## ANN Architecture

The project uses a feedforward Artificial Neural Network built with TensorFlow/Keras.

### Model Structure

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 45 | — |
| Hidden Layer 1 | 64 | ReLU |
| Hidden Layer 2 | 32 | ReLU |
| Output | 1 | Sigmoid |

**Architecture:** 45 → 64 → 32 → 1

**Total Trainable Parameters:** 5,057

### Model Compilation

The model was compiled using:

- Optimizer: Adam
- Loss Function: Binary Crossentropy
- Evaluation Metrics:
  - Accuracy
  - Precision
  - Recall

### Model Training

The following training configuration was used:

- Maximum Epochs: 100
- Batch Size: 32
- Early Stopping: Enabled
- Monitoring Metric: Validation Loss
- Patience: 5
- Restore Best Weights: True

Early Stopping was used to stop training when validation loss stopped improving, helping reduce overfitting and restore the best-performing model weights.

## Model Evaluation

The trained ANN was evaluated using the separate test dataset containing 1,057 customer records.

### Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 79.09% |
| Precision (Churn) | 66.30% |
| Recall (Churn) | 43.42% |
| F1-Score (Churn) | 52.47% |
| ROC-AUC | 0.8414 |

### Confusion Matrix

```text
                  Predicted
                  No     Yes

Actual No         714     62
Actual Yes        159    122
```

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| No Churn | 0.82 | 0.92 | 0.87 |
| Churn | 0.66 | 0.43 | 0.52 |

### Observations

- The model achieved approximately 79% test accuracy.
- It correctly identified 122 customers who churned.
- It missed 159 customers who actually churned.
- The model achieved a ROC-AUC score of approximately 0.84, indicating useful ability to distinguish between churn and non-churn customers.
- Churn recall remains an area for improvement.

The classification threshold used for predictions was 0.5.

## Project Structure

```text
ann_customer_churn/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_ann.keras
│   └── preprocessor.pkl
│
├── tests/
│   └── test_predict.py
│
├── predict.py
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project directory

```bash
cd deep-learning-practice
```

### 3. Install the required libraries

```bash
pip install tensorflow pandas numpy scikit-learn joblib pytest
```

### 4. Run the prediction module

From the `deep-learning-practice` directory:

```bash
python -m ann_customer_churn.predict
```

### 5. Run automated tests

```bash
python -m pytest ann_customer_churn/tests/test_predict.py -v
```

## Future Improvements

- Improve churn recall through class weighting and threshold tuning.
- Experiment with different ANN architectures and hyperparameters.
- Compare ANN performance with traditional machine learning algorithms.
- Add a REST API using FastAPI.
- Develop a simple web interface for customer churn predictions.
- Improve model monitoring and prediction logging.

## Technologies Used

- Python
- TensorFlow and Keras
- Pandas and NumPy
- Scikit-learn
- Joblib
- Pytest