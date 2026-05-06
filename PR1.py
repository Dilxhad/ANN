import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-10, 10, 100)

functions = {
    "Linear" : x,
    "Sigmoid" : 1 / (1 + np.exp(-x)),
    "Tanh" : np.tanh(x),
    "ReLU" : np.maximum(0, x)
}

for i, (name, y) in enumerate(functions.items(), 1):
    plt.subplot(2,2,i)
    plt.plot(x, y)
    plt.title(name)
    plt.grid(True)

plt.tight_layout()
plt.show()
