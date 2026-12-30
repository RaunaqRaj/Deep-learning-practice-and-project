import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score

df = pd.read_csv("ann_customer_churn/data/WA_Fn-UseC_-Telco-Customer-Churn.csv")


df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nMissing values:")
print(df.isnull().sum())

print(
    df[df["TotalCharges"].isnull()][
        ["tenure", "TotalCharges", "Churn"]
    ]
)

df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())
print(df.loc[488, ["tenure", "TotalCharges", "Churn"]])

df = df.drop(columns=["customerID"])

print("Dataset shape:", df.shape)
print(df.head())

categorical_columns = df.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("Categorical columns:", categorical_columns)
print("Numerical columns:", numerical_columns)

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("\nTarget distribution:")
print(y.value_counts())

y = y.map({
    "No" : 0,
    "Yes" : 1
})

print(y.value_counts())
print(y.dtype)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

preprocessor = ColumnTransformer(
   transformers = [
        ("scaler", StandardScaler(), numerical_columns),
        ("encoder", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
   ],
   remainder="drop"
)

X_train_processed = preprocessor.fit_transform(X_train)

X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

X_train_processed = X_train_processed.astype(np.float32)
X_val_processed = X_val_processed.astype(np.float32)
X_test_processed = X_test_processed.astype(np.float32)

y_train = y_train.to_numpy().astype(np.float32)
y_val = y_val.to_numpy().astype(np.float32)
y_test = y_test.to_numpy().astype(np.float32)

print("X_train:", X_train_processed.shape, X_train_processed.dtype)
print("y_train:", y_train.shape, y_train.dtype)

print("X_val:", X_val_processed.shape, X_val_processed.dtype)
print("X_test:", X_test_processed.shape, X_test_processed.dtype)

tf.keras.utils.set_random_seed(42)
model = tf.keras.Sequential([
    tf.keras.Input(shape=(45,)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=20,
    restore_best_weights=True
)

print("Starting ANN training...", flush=True)

history = model.fit(
    X_train_processed,
    y_train,
    validation_data=(X_val_processed, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=2
)

print("Training completed successfully!", flush=True)

val_results = model.evaluate(
    X_val_processed,
    y_val,
    verbose=0
)

print("result : ", val_results)

y_val_prob = model.predict(X_val_processed)

y_val_predict = (y_val_prob >= 0.5).astype(int)

cm = confusion_matrix(y_val, y_val_predict)

print(cm)

print("F1 Score:", f1_score(y_val, y_val_predict))

print(
    "ROC-AUC:",
    roc_auc_score(y_val, y_val_prob)
)

print(
    classification_report(
        y_val,
        y_val_predict,
        target_names=["No Churn", "Churn"]
    )
)

test_results = model.evaluate(
    X_test_processed,
    y_test,
    verbose=0
)

print(test_results)

# Generate probabilities
y_test_prob = model.predict(X_test_processed)

# Convert probabilities into binary predictions
y_test_pred = (y_test_prob >= 0.5).astype(int).ravel()

# Confusion matrix
cm = confusion_matrix(y_test, y_test_pred)

print("\nTest Confusion Matrix:")
print(cm)

# Classification report
print("\nTest Classification Report:")
print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=["No Churn", "Churn"]
    )
)

# Additional metrics
print("F1 Score:", f1_score(y_test, y_test_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_test_prob))

os.makedirs("ann_customer_churn/models", exist_ok=True)

model.save(
    "ann_customer_churn/models/churn_ann.keras"
)

joblib.dump(
    preprocessor,
    "ann_customer_churn/models/preprocessor.pkl"
)

print("Model and preprocessor saved successfully!")