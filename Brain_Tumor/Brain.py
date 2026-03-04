%matplotlib inline

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.cluster import KMeans

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# ===============================
# PATHS
# ===============================
train_dir = "Training"
test_dir = "Testing"

img_size = 128
classes = ['pituitary', 'notumor', 'meningioma', 'glioma']

# ===============================
# LOAD DATA
# ===============================
def load_data(directory):
    data = []
    labels = []

    for label in classes:
        path = os.path.join(directory, label)
        class_num = classes.index(label)

        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)
            image = cv2.resize(image, (img_size, img_size))
            data.append(image)
            labels.append(class_num)

    return np.array(data), np.array(labels)

print("Loading Training Data...")
X_train, y_train = load_data(train_dir)

print("Loading Testing Data...")
X_test, y_test = load_data(test_dir)

X_train = X_train / 255.0
X_test = X_test / 255.0

y_train_cat = to_categorical(y_train, num_classes=4)
y_test_cat = to_categorical(y_test, num_classes=4)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# ===============================
# DATASET DISTRIBUTION
# ===============================
plt.figure(figsize=(6,5))
sns.countplot(x=y_train)
plt.title("Training Dataset Distribution")
plt.show()

# ===============================
# CNN MODEL
# ===============================
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(img_size, img_size, 3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(4, activation='softmax'))

model.compile(optimizer=Adam(),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ===============================
# TRAIN
# ===============================
history = model.fit(
    X_train, y_train_cat,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test_cat),
    verbose=1
)

# ===============================
# PREDICTION
# ===============================
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# ===============================
# METRICS
# ===============================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("\nAccuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=classes))

# ===============================
# CONFUSION MATRIX
# ===============================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes,
            yticklabels=classes)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ===============================
# CORRELATION MATRIX
# ===============================
df = pd.DataFrame(cm, index=classes, columns=classes)

plt.figure(figsize=(6,5))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# ===============================
# ROC CURVE
# ===============================
y_test_bin = label_binarize(y_test, classes=[0,1,2,3])

plt.figure(figsize=(7,6))

for i in range(4):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{classes[i]} (AUC = {roc_auc:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# ===============================
# ELBOW CURVE
# ===============================
X_flat = X_train.reshape(len(X_train), -1)

wcss = []

for i in range(1, 10):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_flat)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(6,5))
plt.plot(range(1,10), wcss)
plt.title("Elbow Curve")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()