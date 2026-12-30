import numpy as np

x = 2.0

y = 3.0

weight = 0.5
bias = 0.0

learning_rate = 0.1

def calculate_loss(prediction , actual) : 

    loss = 0.5 * (prediction - actual) ** 2

    return loss

def forward_propogation(input , weight, bias) : 

    prediction = input * weight + bias

    return prediction

def backpropogation(input, prediction, actual) : 

    weight_gradient = (prediction - actual) * input
    bias_gradient = (prediction - actual)

    return weight_gradient , bias_gradient


epochs = 20

for epoch in range(epochs):

    prediction = forward_propogation(x, weight, bias)
    loss = calculate_loss(prediction, y)

    # Backpropagation
    weight_gradient, bias_gradient = backpropogation(x, prediction, y)

    # Update parameters
    weight -= learning_rate * weight_gradient
    bias -= learning_rate * bias_gradient

    print(
        f"Epoch {epoch + 1} | "
        f"Prediction: {prediction:.4f} | "
        f"Loss: {loss:.4f}"
    )