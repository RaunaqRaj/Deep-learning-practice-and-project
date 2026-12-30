import pytest
from ann_customer_churn.predict import predict_churn

def test_predict_churn_valid_customer():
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

    assert "churn_probability" in result
    assert 0 <= result["churn_probability"] <= 1
    assert result["prediction"] in ["Churn", "No Churn"]

def test_predict_churn_missing_feature():
    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes"
    }

    with pytest.raises(ValueError, match="Missing required customer features"):
        predict_churn(customer)

def test_predict_churn_extra_feature():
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
        "TotalCharges": 780.0,
        "UnexpectedFeature": "Test"
    }

    with pytest.raises(ValueError, match="Unexpected customer features"):
        predict_churn(customer)