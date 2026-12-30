import numpy as np

input = np.array([
    [2, 3],
    [3, 1],
    [2, 4]
])

weights_hidden = np.array([
    [0.5, 0.2, 0.3],
    [0.4, 0.6, 0.1]
])

bias_hidden = np.array([0.1, -0.2, 0.3])

z_hidden = np.dot(input, weights_hidden) + bias_hidden

def relu(z) : 
    return np.maximum(0, z)

hidden_output = relu(z_hidden)

weights_output = np.array([
    [0.4],
    [0.5],
    [0.2]
])

bias_output = np.array([0.1])

def forward_propogation(inputs, weight_hidden, bias_hidden, weights_output, bias_output) :

    z_hidden = np.dot(inputs , weight_hidden) + bias_hidden

    hidden_output = relu(z_hidden)

    z_output = np.dot(hidden_output, weights_output) + bias_output

    output = 1 / (1 + np.exp(-z_output))

    return output

prediction = forward_propogation(input, weights_hidden, bias_hidden, weights_output, bias_output)
print(prediction)

