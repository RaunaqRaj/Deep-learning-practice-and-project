import numpy as np

inputs = np.array([2, 3])

weights = np.array([0.5, 0.2])

bias = -0.5

z = np.dot(inputs, weights) + bias

def step_activation(z) : 
    if z >= 0 : 
        return 1
    
    return 0

result = step_activation(z)

print(result)

actual = 1
predicted = 0
learning_rate = 0.1

def update_weights(inputs, weights, bias, actual, predicted, learning_rate) : 

    error = actual - predicted

    weights = weights + learning_rate * error * inputs
    bias = bias + learning_rate * error

    return weights,bias

updated_weights , updated_bais = update_weights(
    inputs,
    weights,
    bias,
    actual,
    predicted,
    learning_rate
)

print("New Weights : ", updated_weights)
print("New Bias : ", updated_bais)

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 1])

weights = np.zeros(2)
bias = 0.0

learning_rate = 0.1
epochs = 10

for epoch in range(epochs) : 

    for input, actual in zip(X, y) : 

        z = np.dot(input, weights) + bias

        predicted = step_activation(z)

        weights , bias = update_weights(
            input,
            weights,
            bias,
            actual,
            predicted,
            learning_rate
        )

    print(f"Epoch : {epoch + 1} Completed")

    print("final Weights : ", weights)
    print("final bias : ", bias)

print("\nTesting trained perceptron:")

for inputs in X:
    z = np.dot(inputs, weights) + bias
    prediction = step_activation(z)

    print(f"Input: {inputs} | Prediction: {prediction}")