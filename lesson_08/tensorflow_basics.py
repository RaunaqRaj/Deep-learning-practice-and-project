import tensorflow as tf
import numpy as np

X_train = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6]
])

y_train = np.array([
    0,
    0,
    0,
    1,
    1,
    1
])

X_test = np.array([
    [1.5],
    [2.5],
    [3.5],
    [4.5],
    [5.5]
])

y_test = np.array([0, 0, 1, 1, 1])

tf.keras.utils.set_random_seed(42)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(4, activation="relu", input_shape=(2,)),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=300,
    batch_size=2,
    verbose=0
)

predictions = model.predict(X_train, verbose=0)

prediction_classes = (predictions >= 0.5).astype(int)
print(prediction_classes)

print("Probabilities:")
print(predictions.flatten())

print("Predicted classes:")
print((predictions >= 0.5).astype(int).flatten())

for layer in model.layers:
    print("\nLayer:", layer.name)
    print("Weights and biases:")
    print(layer.get_weights())

loss , accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("Total Loss : ", loss)
print("accuracy : ", accuracy)

model.save("my_neural_network.keras")

loaded_model = tf.keras.models.load_model("my_neural_network.keras")

predictions = loaded_model.predict(X_test)

print(predictions)

loss, accuracy = loaded_model.evaluate(
    X_test,
    y_test
)

print("Loss : ",loss)
print("Accuracy : ", accuracy * 100)