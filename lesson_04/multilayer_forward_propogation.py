import numpy as np

def relu(z) : 
    return np.maximum(0, z)

def sigmoid(z) :
    return 1 / (1 + np.exp(-z))

inputs = np.array([2, 3])

weights_layer_1 = np.array([
    [0.5, 0.2, 0.3],
    [0.4, 0.6, 0.1]
])

bias_layer_1 = np.array([0.1, -0.2, 0.3])

weights_layer_2 = np.array([
    [0.2, 0.5],
    [0.4, 0.3],
    [0.6, 0.1]
])

bias_layer_2 = np.array([0.1, -0.1])

weights_layer_3 = np.array([
    [0.2],
    [0.4],
])

bias_layer_3 = np.array([0.1])

z1 = np.dot(inputs, weights_layer_1) + bias_layer_1
a1 = relu(z1)

z2 = np.dot(a1, weights_layer_2) + bias_layer_2
a2 = relu(z2)

z3 = np.dot(a2, weights_layer_3) + bias_layer_3
a3 = sigmoid(z3)

print("Hidden Layer 1 : ", a1)
print("Hidden Layer 2 : ", a2)
print("final Output : ", a3)

