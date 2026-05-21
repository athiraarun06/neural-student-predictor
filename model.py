import numpy as np


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.w1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return x > 0

    def softmax(self, x):
        exp = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward(self, x):
        self.z1 = np.dot(x, self.w1) + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = np.dot(self.a1, self.w2) + self.b2
        return self.softmax(self.z2)

    def train(self, x, y, epochs=1000, learning_rate=0.01):
        losses = []

        for _ in range(epochs):
            output = self.forward(x)

            y_onehot = np.zeros_like(output)
            y_onehot[np.arange(len(y)), y] = 1

            loss = -np.mean(np.sum(y_onehot * np.log(output + 1e-8), axis=1))
            losses.append(loss)

            dz2 = output - y_onehot
            dw2 = np.dot(self.a1.T, dz2) / len(x)
            db2 = np.mean(dz2, axis=0, keepdims=True)

            dz1 = np.dot(dz2, self.w2.T) * self.relu_derivative(self.z1)
            dw1 = np.dot(x.T, dz1) / len(x)
            db1 = np.mean(dz1, axis=0, keepdims=True)

            self.w1 -= learning_rate * dw1
            self.b1 -= learning_rate * db1
            self.w2 -= learning_rate * dw2
            self.b2 -= learning_rate * db2

        return losses

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

    def save_weights(self, path="models/trained_weights.npy"):
        np.save(path, {
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2
        }, allow_pickle=True)

    def load_weights(self, path="models/trained_weights.npy"):
        weights = np.load(path, allow_pickle=True).item()
        self.w1 = weights["w1"]
        self.b1 = weights["b1"]
        self.w2 = weights["w2"]
        self.b2 = weights["b2"]