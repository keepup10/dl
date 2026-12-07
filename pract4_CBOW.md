````
# 1. Import libraries
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import GlobalAveragePooling1D, Dense

# 2. Prepare text data
sentences = [
    "the cat sits on mat",
    "the dog plays in park",
    "the cat plays with dog",
    "the dog sits on mat"
]

# 3. Tokenization
tokenizer = tf.keras.preprocessing.text.Tokenizer()
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences)
vocab_size = len(tokenizer.word_index) + 1

# 4. Generate CBOW training data
contexts = []
targets = []

window = 2

for sentence in sequences:
    for i in range(window, len(sentence)-window):
        context = sentence[i-window:i] + sentence[i+1:i+window+1]
        target = sentence[i]

        contexts.append(context)
        targets.append(target)

contexts = np.array(contexts)
targets = np.array(targets)

# 5. Build CBOW model
model = Sequential([
    Embedding(vocab_size, 32, input_length=4),
    GlobalAveragePooling1D(),
    Dense(vocab_size, activation='softmax')
])

# 6. Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 7. Train model
model.fit(
    contexts,
    targets,
    epochs=100,
    verbose=1
)

# 8. Display vocabulary
print("Vocabulary:", tokenizer.word_index)

# 9. Predict target word
prediction = model.predict(contexts[:1])
predicted_word_id = np.argmax(prediction)

print("Predicted Word:",
      tokenizer.index_word.get(predicted_word_id, "Unknown"))
````
