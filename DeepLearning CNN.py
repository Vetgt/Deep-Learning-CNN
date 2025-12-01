import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

# Load and preprocess data
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize and reshape data
x_train = x_train[..., tf.newaxis] / 255.0
x_test = x_test[..., tf.newaxis] / 255.0

# Training parameters
learning_rate = 0.010
num_steps = 2000
batch_size = 64

# Build the CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, 5, activation='relu', input_shape=(28, 28, 1)),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(1024, activation='relu'),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(10)
])

# Compile the model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Create training dataset
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(10000).repeat().batch(batch_size)

# Train the model
model.fit(train_dataset, steps_per_epoch=num_steps, epochs=1)

# Evaluate on test set
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'\nTest accuracy: {test_acc:.4f}')

# Make predictions
n_images = 3
test_images = x_test[:n_images]
predictions = model.predict(test_images)
pred_classes = tf.argmax(predictions, axis=1).numpy()

# Display results
for i in range(n_images):
    plt.imshow(test_images[i].squeeze(), cmap='gray')
    plt.show()
    print(f"Model prediction: {pred_classes[i]}")