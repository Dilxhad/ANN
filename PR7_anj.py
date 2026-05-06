import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
data = load_iris()
X = data.data
y = data.target
Y = np.eye(3)[y]
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=1
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
input_neurons = 4
hidden_layers = 1
hidden_neurons = 100
output_neurons = 3
learning_rate = 0.01
epochs = 1000
W1 = np.random.randn(input_neurons, hidden_neurons)
W2 = np.random.randn(hidden_neurons, output_neurons)
def relu(x):
    return np.maximum(0, x)
def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)
for i in range(epochs):
    hidden_output = relu(np.dot(X_train, W1))
    final_output = softmax(np.dot(hidden_output, W2))
    error = final_output - Y_train
    dW2 = np.dot(hidden_output.T, error)
    dW1 = np.dot(X_train.T, np.dot(error, W2.T) * (hidden_output > 0))
    W2 = W2 - learning_rate * dW2
    W1 = W1 - learning_rate * dW1
hidden_output = relu(np.dot(X_test, W1))
final_output = softmax(np.dot(hidden_output, W2))
predicted = np.argmax(final_output, axis=1)
actual = np.argmax(Y_test, axis=1)
flowers = ["Setosa", "Versicolor", "Virginica"]
print("Multiclass Classification of Iris Flowers")
print("----------------------------------------")
print("Hidden Layers =", hidden_layers)
print("Neurons in Hidden Layer =", hidden_neurons)
print("Activation Function = ReLU")
print("Output Neurons =", output_neurons)
print("Optimization = Gradient Descent")
print("Threshold = Highest Probability Selected\n")
for i in range(10):
    print("Predicted:", flowers[predicted[i]],
          "| Actual:", flowers[actual[i]])
In [1]:
accuracy = np.mean(predicted == actual) * 100
print("\nAccuracy =", accuracy, "%")