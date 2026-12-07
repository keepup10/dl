````
# 1. Import libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# 2. Load dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

# 3. Normalize data
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 4. Select normal data (digit zero)
normal_train = x_train[y_train == 0]
normal_test = x_test[y_test == 0]

# 5. Flatten images
normal_train = normal_train.reshape(-1, 784)
normal_test = normal_test.reshape(-1, 784)

# 6. Define Autoencoder
input_layer = Input(shape=(784,))

encoded = Dense(128, activation='relu')(input_layer)
encoded = Dense(32, activation='relu')(encoded)

decoded = Dense(128, activation='relu')(encoded)
decoded = Dense(784, activation='sigmoid')(decoded)

autoencoder = Model(input_layer, decoded)

# 7. Compile model
autoencoder.compile(
    optimizer='adam',
    loss='mse'
)

# 8. Train model
autoencoder.fit(
    normal_train,
    normal_train,
    epochs=5,
    batch_size=256,
    validation_data=(normal_test, normal_test)
)

# 9. Calculate reconstruction error
reconstructed = autoencoder.predict(normal_test)

error = np.mean(
    np.square(normal_test - reconstructed),
    axis=1
)

# 10. Display result
print("Average Reconstruction Error:", np.mean(error))

plt.hist(error, bins=30)
plt.title("Reconstruction Error")
plt.xlabel("Error")
plt.ylabel("Frequency")
plt.show()
````
