import os
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

data_path = "C:\\Users\\474854\\Desktop\\My projects\\My AI\\Data\\images_original"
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
