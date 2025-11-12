import os
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Define directories
app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_dir = os.path.join(app_dir, "model", "saved_model")
model_path = os.path.join(model_dir, "mnist_cnn.h5")
plot_dir = os.path.join(app_dir, "model", "plots")
plot_path = os.path.join(plot_dir, "training_history.png")

# Prepare the MNIST data with augmentation
def load_and_prepare_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train[..., tf.newaxis]
    x_test = x_test[..., tf.newaxis]
    return x_train, y_train, x_test, y_test

# Data augmentation layer
def get_data_augmentation():
    return tf.keras.Sequential([
        layers.RandomRotation(0.1),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom(0.1, 0.1),
    ])

# Define the improved CNN model
def build_model(input_shape=(28, 28, 1), num_classes=10):
    model = models.Sequential([
        get_data_augmentation(),
        layers.Conv2D(32, 3, padding='same', activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def plot_history(history):
    plt.figure(figsize=(8,5))
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Training History')
    plt.xlabel('Epoch')
    plt.ylabel('Value')
    plt.legend()
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()

def main():
    x_train, y_train, x_test, y_test = load_and_prepare_data()
    model = build_model()
    model.build(input_shape=(None, 28, 28, 1))  # Explicitly build the model for summary
    model.summary()
    history = model.fit(x_train, y_train, epochs=15, batch_size=64, validation_data=(x_test, y_test))
    os.makedirs(model_dir, exist_ok=True)
    model.save(model_path)
    plot_history(history)
    print(f"Model trained and saved to {model_path}")
    print(f"Training history plot saved to {plot_path}")

if __name__ == "__main__":
    main()