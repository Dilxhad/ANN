import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import OneHotEncoder

# -----------------------------
# Data
# -----------------------------
X, y = load_iris(return_X_y=True)
y = y.reshape(-1, 1)

enc = OneHotEncoder(sparse_output=False)
y = enc.fit_transform(y)

# -----------------------------
# Init
# -----------------------------
np.random.seed(0)

input_size = X.shape[1]
hidden_size = 100
output_size = y.shape[1]

W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))

W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))

lr = 0.01


# -----------------------------
# Functions
# -----------------------------
def relu(x):
    return np.maximum(0, x)


def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


# -----------------------------
# Training
# -----------------------------
for epoch in range(300):

    # Forward
    z1 = X @ W1 + b1
    a1 = relu(z1)

    z2 = a1 @ W2 + b2
    a2 = softmax(z2)

    # Loss
    loss = -np.mean(y * np.log(a2 + 1e-9))

    # Backward
    dz2 = a2 - y
    dW2 = a1.T @ dz2 / X.shape[0]
    db2 = np.mean(dz2, axis=0, keepdims=True)

    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1 / X.shape[0]
    db1 = np.mean(dz1, axis=0, keepdims=True)

    # Update
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if epoch % 50 == 0:
        print("Loss:", loss)

# -----------------------------
# Prediction
# -----------------------------
pred = np.argmax(a2, axis=1)
true = np.argmax(y, axis=1)

print("Accuracy:", np.mean(pred == true))