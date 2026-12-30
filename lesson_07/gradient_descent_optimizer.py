import numpy as np

x = 2.0
y = 6.0

weight = 0.5
bias = 0.0

learning_rate = 0.1
epochs = 10

momentum = 0.9

weight_m = 0.0
weight_v = 0.0

bias_m = 0.0
bias_v = 0.0

beta = 0.9
beta2 = 0.999
epsilon = 1e-8

weight_square_avg = 0.0
bias_square_avg = 0.0

def forward_propogation(x, weight, bias) : 

    prediction = x * weight + bias

    return prediction

def calculate_loss(prediction, actual) : 

    loss = 0.5 * (prediction - actual) ** 2

    return loss

def calculate_gradients(x, prediction, actual) : 

    weight_gradient = (prediction - actual) * x
    bias_gradient = prediction - actual

    return weight_gradient, bias_gradient

for epoch in range(epochs) : 
    prediction = forward_propogation(x, weight, bias)

    loss = calculate_loss(prediction, y)

    weight_gradient , bias_gradient = calculate_gradients(x, prediction, y)

    # weight_velocity = (
    #     momentum * weight_velocity + (1 - momentum) * weight_gradient
    # )

    # bias_velocity = (
    #     momentum * bias_velocity + (1 - momentum) * bias_gradient
    # )

    weight_square_avg = (
        beta * weight_square_avg + (1 - beta) * weight_gradient ** 2
    )

    bias_square_avg = (
        beta * bias_square_avg + (1 - beta) * bias_gradient ** 2
    )

    weight_m = beta * weight_m + (1 - beta) * weight_gradient
    weight_v = beta2 * weight_v + (1 - beta2) * weight_gradient ** 2

    bias_m = beta * bias_m + (1 - beta) * bias_gradient
    bias_v = beta2 * bias_v + (1 - beta2) * bias_gradient ** 2

    t = epoch + 1

    weight_m_corrected = weight_m / (1 - beta ** t)
    weight_v_corrected = weight_v / (1 - beta2 ** t)

    bias_m_corrected = bias_m / (1 - beta ** t)
    bias_v_corrected = bias_v / (1 - beta2 ** t)

    weight -= learning_rate * weight_m_corrected / (np.sqrt(weight_v_corrected) + epsilon)
    bias-= learning_rate * bias_m_corrected / (np.sqrt(bias_v_corrected) + epsilon)
    
    print(f"epoch : {epoch}")
    print(f"prediction : {prediction}")
    print(f"loss : {loss}")