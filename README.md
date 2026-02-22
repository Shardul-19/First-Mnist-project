# First-Mnist-project
# MNIST Digit Recognition (97% Accuracy)

Neural network that recognizes handwritten digits (0-9) using TensorFlow/Keras.

![MNIST](https://upload.wikimedia.org/wikipedia/commons/2/27/MnistExamples.png)

## 🚀 Quick Start (Colab)

1. Open [Google Colab](https://colab.research.google.com)
2. Copy-paste code → **Runtime → Run all**
3. Get **97% accuracy** in 2 minutes

## 📋 Code

```python
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np

# Load & preprocess
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, x_test = x_train/255.0, x_test/255.0
y_train, y_test = to_categorical(y_train, 10), to_categorical(y_test, 10)

# Build model
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(x_train, y_train, epochs=10, batch_size=128, validation_split=0.2)

# Results
print(f"Test accuracy: {model.evaluate(x_test, y_test):.2%}")[1]

# Visualize
preds = model.predict(x_test[:5]).argmax(1)
plt.imshow(x_test, cmap='gray')
plt.title(f'True: {y_test.argmax()}, Pred: {preds}')
plt.show()
