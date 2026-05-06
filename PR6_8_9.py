import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))
def dw_sig(x):
    return x * (1-x)

x = np.array([
    [0,0],[0,1],[1,0],[1,1]
])
y = np.array([
    [0],[1],[1],[0]
])
np.random.seed(1)
w1 = np.random.rand(2,2)
b1 = np.random.rand(1,2)
w2 = np.random.rand(2,1)
b2 = np.random.rand(1,1)
lr = 0.1

for epoch in range(10000):
    # Forward prop
    h = sigmoid(np.dot(x, w1) + b1)
    o = sigmoid(np.dot(h, w2) + b2)

    err = y-o
    # Backprop
    d2 = err * dw_sig(o)
    d1 = np.dot(d2, w2.T) * dw_sig(h)

    # Updates
    w2 += lr * np.dot(h.T, d2)
    w1 += lr * np.dot(x.T, d1)
    b2 += lr * np.sum(d2)
    b1 += lr * np.sum(d1)

print("Output: ", np.round(o))
print("Error: ", err)