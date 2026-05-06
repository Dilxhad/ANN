import numpy as np

x = np.array([
    [1,1,-1,-1],
    [1,-1,-1,1],
    [-1,1,1,-1],
    [1,-1,1,-1]
])

w = sum(np.outer(x[i], x[i]) for i in range(len(x)))
np.fill_diagonal(w,0)
print("Weight matrix:\n", w)

test = [1,1,-1,-1]

output = np.dot(test, w)
recall = np.where(output>=0, 1, -1)

print("Input: ",test)
print("Recovered Input: ",recall)