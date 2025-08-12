import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Load Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Experiment with different K values
k_values = range(1, 11)
accuracies = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)
    if k == 3:  # Save confusion matrix for K=3 example
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5,5))
        plt.imshow(cm, cmap="Blues", alpha=0.7)
        plt.title(f"Confusion Matrix (K=3)")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='black')
        plt.savefig('output/figures/confusion_matrix_kNN.png')
        plt.close()

# Plot accuracy vs k
plt.figure(figsize=(8,5))
plt.plot(k_values, accuracies, marker='o')
plt.title("KNN Accuracy vs K (Iris Dataset)")
plt.xlabel("K (Neighbors)")
plt.ylabel("Accuracy")
plt.savefig('output/figures/accuracy_vs_k.png')
plt.close()

print("Best K:", k_values[np.argmax(accuracies)], "with accuracy:", max(accuracies))

# (Optional) Decision boundary plot for first 2 features
from matplotlib.colors import ListedColormap
def plot_decision_boundary(X, y, knn):
    h = .02
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    X = X[:, :2]  # Take first two features
    knn.fit(X, y)
    x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
    y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(8,6))
    plt.contourf(xx, yy, Z, cmap=cmap_light)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k', cmap=ListedColormap(['red', 'green', 'blue']))
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("KNN Decision Boundary (K=3, first 2 features)")
    plt.savefig('output/figures/decision_boundary.png')
    plt.close()

plot_decision_boundary(X_scaled, y, KNeighborsClassifier(n_neighbors=3))
