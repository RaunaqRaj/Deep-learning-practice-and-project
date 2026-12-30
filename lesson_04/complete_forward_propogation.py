import numpy as np

def relu(z) : 
    return np.maximum(0, z)

def sigmoid(z) : 
    return 1 / (1 + np.exp(-z))

def forward_propogation(inputs, weights, biases) : 

    activation = inputs

    for i  in range(len(weights) - 1) : 
        z = np.dot(activation , weights[i]) + biases[i]

        activation = relu(z)

    z_output = (np.dot(activation, weights[-1]) + biases[-1])

    output = sigmoid(z_output)

    return output

inputs = np.array([
    [2, 3],
    [1, 4],
    [5, 2]
])

weights1 = np.array([
    [0.5, 0.2, 0.3],
    [0.4, 0.6, 0.1]
])

bias1 = np.array([0.1, -0.2, 0.3])

weights2 = np.array([
    [0.2, 0.5],
    [0.4, 0.3],
    [0.6, 0.1]
])

bias2 = np.array([0.1, -0.1])

weights3 = np.array([
    [0.5],
    [0.4]
])

bias3 = np.array([0.2])

weights = [weights1, weights2, weights3]
biases = [bias1, bias2, bias3]

result = forward_propogation(inputs, weights, biases)

print(result)
