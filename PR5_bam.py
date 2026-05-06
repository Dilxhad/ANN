import numpy as np

x = np.array([
    [1, -1, 1], [-1, 1, -1]
])
y = np.array([
    [1, 1], [1, -1]
])

W = sum(np.outer(x[i], y[i]) for i in range(len(x)))
print("Weight Matrix:\n", W)

# Test
x_test = [1, 1, 1]

# Forward recall X -> Y
y_out = np.dot(x_test, W)
y_rec = np.where(y_out >= 0, 1, -1)

# Backward recall Y -> X
x_out = np.dot(y_rec, W.T)
x_rec = np.where(x_out >= 0, 1, -1)

print(f"Input: {x_test}\nAssociated Output: {y_rec}\nRecovered Input: {x_rec} ")
