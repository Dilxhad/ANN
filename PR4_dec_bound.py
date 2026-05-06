import numpy as np
import matplotlib.pyplot as plt

x = np.array([
    [0,0],[0,1],[1,0],[1,1]
])
y = np.array([0,0,0,1])

w = np.zeros(2)
b = 0.25
lr = 0.1

def activation(net):
    return 1 if net >= 0 else 0

for epoch in range(10):
    print("Epoch: ", epoch+1)
    for i in range(len(x)):
        net = np.dot(w,x[i]) + b
        output = activation(net)
        error = y[i] - output

        w += lr * error * x[i]
        b += lr * error
        print(f"Input: {x[i]}\tOutput: {output}\tTarget: {y[i]}\tError: {error}")

print(f"Final weight : {w}\nFinal bias : {b}")

for i in range(len(x)):
    m = 'o' if y[i] == 0 else 's'
    plt.scatter(x[i][0], x[i][1], marker=m)

# Line eqn:
# w0x + w1y + b = 0
# y = - (w0x + b) / w1
x_val = np.linspace(-0.5,2.5,100)
if w[1] != 0:
    y = - (w[0] * x_val + b) / w[1]
    plt.plot(x_val, y)

plt.title("Decision Boundary")
plt.xlabel("X1")
plt.ylabel("X1")
plt.grid(True)
plt.show()
