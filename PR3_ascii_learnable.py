import numpy as np

# ====================== PERCEPTRON - EVEN or ODD (ASCII Input) ======================

# Input: ASCII values of '0' to '9'
ascii_values = np.array([48, 49, 50, 51, 52, 53, 54, 55, 56, 57])

# Convert ASCII to actual digits (0 to 9)
digits = ascii_values - 48

# Convert digits to 4-bit binary (this helps perceptron learn better)
X = np.array([
    [0, 0, 0, 0],  # 0
    [0, 0, 0, 1],  # 1
    [0, 0, 1, 0],  # 2
    [0, 0, 1, 1],  # 3
    [0, 1, 0, 0],  # 4
    [0, 1, 0, 1],  # 5
    [0, 1, 1, 0],  # 6
    [0, 1, 1, 1],  # 7
    [1, 0, 0, 0],  # 8
    [1, 0, 0, 1]  # 9
])

# Target: 1 = Even, 0 = Odd
y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

# Initialize weights and bias
weights = np.zeros(4)
bias = 0
learning_rate = 0.2

print("Training Perceptron...\n")

# Training
for epoch in range(25):
    for i in range(len(X)):
        net = np.dot(weights, X[i]) + bias
        prediction = 1 if net > 0 else 0

        error = y[i] - prediction
        weights += learning_rate * error * X[i]
        bias += learning_rate * error

print("Training Completed!\n")
print("Testing Results:\n")
print("ASCII | Digit | Predicted")
print("-" * 40)

# Testing
for i in range(10):
    net = np.dot(weights, X[i]) + bias
    prediction = 1 if net > 0 else 0
    result = "Even" if prediction == 1 else "Odd"

    print(f"  {ascii_values[i]}   |   {digits[i]}    |   {result}")