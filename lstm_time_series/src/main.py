import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

np.random.seed(42)
tf.keras.utils.set_random_seed(42)

time = np.arange(0, 100, 0.1)

series = np.sin(time)

sequence_length = 20

X = []
y = []

for i in range(len(series) - sequence_length) : 

    X.append(series[i:i + sequence_length])
    y.append(series[i + sequence_length])

X = np.array(X)
y = np.array(y)

X = X.reshape(X.shape[0] , X.shape[1], 1)

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

model = tf.keras.Sequential([
    tf.keras.Input(shape=(20, 1)),

    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

history = model.fit(
    X_train,
    y_train,
    batch_size=32,
    epochs=20,
    validation_split=0.2,
    verbose=1
)

test_loss, test_mae = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

predictions = model.predict(X_test)

plt.figure(figsize=(12, 5))

plt.plot(y_test, label="Actual Values")
plt.plot(predictions.flatten(), label="Predicted Values")

plt.title("LSTM: Actual vs Predicted")
plt.xlabel("Time Steps")
plt.ylabel("Value")

plt.legend()
plt.show()

model.save("lstm_time_series/models/sine_lstm.keras")
loaded_model = tf.keras.models.load_model(
    "lstm_time_series/models/sine_lstm.keras"
)