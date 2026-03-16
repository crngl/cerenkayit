import os
import cv2
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix, classification_report

model = joblib.load("model/clothing_model.pkl")

dataset_path = "dataset"

X = []
y = []

for category in os.listdir(dataset_path):

    category_path = os.path.join(dataset_path, category)

    for img_name in os.listdir(category_path):

        img_path = os.path.join(category_path, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img,(100,100))
        img = img.flatten()

        X.append(img)
        y.append(category)

X = np.array(X)

pred = model.predict(X)

print("\nClassification Report:\n")
print(classification_report(y, pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y, pred))