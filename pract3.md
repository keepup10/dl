````
# 1. Import libraries
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense

# 2. Load dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

# 3. Preprocessing
x_train = x_train / 255.0
x_test = x_test / 255.0

# 4. Define CNN architecture
model = Sequential([
    Conv2D(32, (3,3), activation='relu',
           input_shape=(32,32,3)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

# 5. Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 6. Train model
history = model.fit(
    x_train, y_train,
    epochs=5,
    validation_data=(x_test, y_test)
)

# 7. Evaluate model
loss, accuracy = model.evaluate(x_test, y_test)

print("Test Accuracy:", accuracy)

# 8. Plot accuracy
plt.plot(history.history['accuracy'])
plt.title('Image Classification Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.show()
````
