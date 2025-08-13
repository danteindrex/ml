import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

def decision_tree_example():
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = DecisionTreeClassifier(random_state=42, max_depth=3)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nFeature Importance:")
    for i, importance in enumerate(model.feature_importances_):
        print(f"{iris.feature_names[i]}: {importance:.4f}")
    
    return model

def visualize_tree(model):
    plt.figure(figsize=(12, 8))
    plot_tree(model, filled=True, feature_names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
              class_names=['setosa', 'versicolor', 'virginica'])
    plt.title("Decision Tree Visualization")
    plt.show()

if __name__ == "__main__":
    model = decision_tree_example()
    # visualize_tree(model)  # Uncomment to visualize the tree