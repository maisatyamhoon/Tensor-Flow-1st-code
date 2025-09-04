import tensorflow as tf
from tensorflow import keras
import numpy as np

# --- 1. Load the Dataset ---
# This is the same MNIST dataset of handwritten digits
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# --- 2. Preprocess the Data ---
# We scale the pixel values from their original range of 0-255 to a new range of 0-1.
# Neural networks work much better with small, normalized values.
X_train = X_train / 255.0
X_test = X_test / 255.0

# --- 3. Build the Neural Network Model ---
# We use a 'Sequential' model, which is a simple stack of layers.
model = keras.Sequential([
    # This first layer flattens the 28x28 pixel images into a 1D array of 784 pixels.
    keras.layers.Flatten(input_shape=(28, 28)),

    # This is a fully connected "Dense" layer with 128 neurons (or nodes).
    # The 'relu' activation function is a standard choice for hidden layers.
    keras.layers.Dense(128, activation='relu'),

    # This is the output layer. It has 10 neurons, one for each digit (0-9).
    # 'softmax' activation converts the outputs into probabilities, telling us
    # how likely the image is to be each digit.
    keras.layers.Dense(10, activation='softmax')
])

# --- 4. Compile the Model ---
# Before training, we configure the model's learning process.
model.compile(optimizer='adam', # 'adam' is an efficient, popular optimizer
              loss='sparse_categorical_crossentropy', # A common loss function for classification
              metrics=['accuracy']) # We want to track the accuracy

# --- 5. Train the Model ---
# model.fit() does the training. An 'epoch' is one full pass over the entire training dataset.
print("Starting model training...")
# We store the training history to easily access the final training accuracy
history = model.fit(X_train, y_train, epochs=5)
print("Training finished.")

# --- 6. Evaluate and Check Accuracy ---
print("\n--- Model Evaluation ---")

# The final training accuracy is the last one recorded in the 'history' object
final_train_accuracy = history.history['accuracy'][-1]
print(f"Final Training Accuracy: {final_train_accuracy * 100:.2f}%")

# Now, we evaluate the model's performance on the 'test' dataset, which it has never seen before.
# This is the true measure of the model's performance.
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=2)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")