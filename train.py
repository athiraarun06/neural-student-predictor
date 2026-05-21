import os
import matplotlib.pyplot as plt
from dataset import load_data
from model import NeuralNetwork


os.makedirs("models", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

(x_train, x_test, y_train, y_test), scaler, encoder = load_data()

model = NeuralNetwork(input_size=4, hidden_size=8, output_size=3)

losses = model.train(x_train, y_train, epochs=2000, learning_rate=0.05)

predictions = model.predict(x_test)
accuracy = (predictions == y_test).mean() * 100

print(f"Model Accuracy: {accuracy:.2f}%")
with open("models/accuracy.txt", "w") as f:
    f.write(f"{accuracy:.2f}")

model.save_weights("models/trained_weights.npy")

plt.plot(losses)
plt.title("Training Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.savefig("graphs/loss_curve.png")
plt.show()