import pandas as pd
import tensorflow as tf
import joblib
import numpy as np

model = tf.keras.models.load_model("ann_customer_churn/models/churn_ann.keras")

preprocessor = joblib.load("ann_customer_churn/models/preprocessor.pkl")

def predict_churn(customer_data) : 

    required_columns = preprocessor.feature_names_in_

    missing_columns = set(required_columns) - set(customer_data.keys())

    if missing_columns:
        raise ValueError(
            f"Missing required customer features: {missing_columns}"
        )

    extra_columns = set(customer_data.keys()) - set(required_columns)

    if extra_columns:
        raise ValueError(
            f"Unexpected customer features: {extra_columns}"
        )

    customer_df = pd.DataFrame([customer_data])

    processed_data = preprocessor.transform(customer_df)
    processed_data = processed_data.astype(np.float32)

    probability = model.predict(processed_data, verbose=0)[0][0]

    predicted_class = "Churn" if probability >= 0.5 else "No Churn"

    return {
        "churn_probability" : float(probability),
        "prediction" : predicted_class
    }

if __name__ == "__main__":
    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 65.0,
        "TotalCharges": 780.0
    }

    result = predict_churn(customer)
    print(result)