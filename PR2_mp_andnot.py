import numpy as np

x = np.array([
    [0,0], [0,1], [1,0], [1,1]
])

def and_not(a, b):
    w1 = 1
    w2 = -1
    theta = 1

    net = w1*a + w2*b
    
    if net >= theta:
        return 1
    else:
        return 0

for x1, x2 in x:
    y = and_not(x1, x2)
    print(f"{x1} {x2} | {y}")