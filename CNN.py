import os
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from pathlib import Path

base_dir = Path(__file__).resolve().parent
data_path = base_dir/"Data" / "images_original"
genres = sorted(os.listdir(data_path))
img_size = 128
images = []
labels = []
for genre in genres:
    genre_path = os.path.join(data_path, genre)
    for filename in os.listdir(genre_path):
        filepath = os.path.join(genre_path, filename)
        try:
            img = Image.open(filepath).convert("RGB")
            img = img.resize((img_size, img_size))
            img_array = np.array(img)/255
            images.append(img_array)
            labels.append(genre)
        except Exception as e:
            print(f"Error with file:{filename}")
X = np.array(images)
print(f"Data shape:{X.shape}")
le = LabelEncoder()
y = le.fit_transform(labels)
print(f"Genres and their numbers:{dict(zip(le.classes_, range(len(le.classes_))))}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42, stratify = y)

model = models.Sequential([
    layers.Conv2D(32,(3, 3), activation = "relu", input_shape=(img_size, img_size, 3)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64,(3, 3), activation = "relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128,(3, 3), activation = "relu"),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation = "softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics = ["accuracy"]
)
model.summary()

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data = (X_test, y_test))


plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train accuracy")
plt.plot(history.history["val_accuracy"], label = "Test accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Accuracy in epochs")

plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="Train loss")
plt.plot(history.history["val_loss"], label = "Test loss")
plt.xlabel("Epoch")
plt.ylabel("Error")
plt.legend()
plt.title("Error in epochs")

plt.tight_layout()
plt.savefig("cnn_training_history.png")
plt.show()
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Точность CNN на test:{test_accuracy:.2%}")

model.save("music_genre_cnn.h5")