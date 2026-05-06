import numpy as np

x = np.array([48,49,50,51,52,53,54,55,56,57])

weight = 0.25
bias = -0.5

print("ASCII\tDigit\tPrediction")
for i in range(len(x)):
    a = int(chr(x[i]))
    if a%2 == 0:
        print(f"{x[i]}\t\t{a}\t\t1 (Even)")
    else:
        print(f"{x[i]}\t\t{a}\t\t0 (Odd)")