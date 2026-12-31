import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

(X_train, y_train), (X_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)

model = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        pool_size = (2, 2)
    ),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

predictions = model.predict(X_test)

predicted_classes = np.argmax(predictions, axis=1)

print("Actual Labels : " , y_test[:10])
print("Predicted Labels : ", predicted_classes[:10])

cm = confusion_matrix(y_test, predicted_classes)

print(cm)

print(classification_report(y_test, predicted_classes))

model.save("cnn_project/models/fashion_cnn.keras")

loaded_model = tf.keras.models.load_model(
    "cnn_project/models/fashion_cnn.keras"
)

test_predictions = loaded_model.predict(X_test[:5])

print(np.argmax(test_predictions, axis=1))