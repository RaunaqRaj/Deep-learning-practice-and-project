import numpy as np
import tensorflow as tf

# Training data
X_train = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [8, 9],
    [9, 10],
    [10, 11]
], dtype=np.float32)

y_train = np.array([
    0, 0, 0, 0, 0,
    1, 1, 1, 1, 1
], dtype=np.float32)


# Testing data
X_test = np.array([
    [2.5, 3.5],
    [4.5, 5.5],
    [5.5, 6.5],
    [7.5, 8.5]
], dtype=np.float32)

y_test = np.array([
    0, 0, 1, 1
], dtype=np.float32)

tf.keras.utils.set_random_seed(42)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(2,)),
    tf.keras.layers.Dense(8, activation="relu", input_shape=(2,)),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs = 300,
    batch_size=2,
    verbose=0
)

loss, accuracy = model.evaluate(
    X_test,
    y_test,
)

predictions = model.predict(X_test)

model.save("practice_neural_network.keras")

loaded_model = tf.keras.models.load_model("practice_neural_network.keras")

loaded_predictions = loaded_model.predict(X_test)
print(loaded_predictions)
