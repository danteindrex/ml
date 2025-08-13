import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import load_iris, make_regression
import matplotlib.pyplot as plt

def knn_classification():
    print("KNN Classification Example:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    return model, scaler

def knn_regression():
    print("\n\nKNN Regression Example:")
    print("=" * 40)
    
    X, y = make_regression(n_samples=1000, n_features=1, noise=20, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = KNeighborsRegressor(n_neighbors=5)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    return model, X_test, y_test, y_pred

def find_optimal_k():
    print("\n\nFinding Optimal K:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    k_range = range(1, 21)
    accuracies = []
    
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies.append(accuracy)
        print(f"k={k}: Accuracy = {accuracy:.4f}")
    
    optimal_k = k_range[np.argmax(accuracies)]
    print(f"\nOptimal k: {optimal_k} with accuracy: {max(accuracies):.4f}")
    
    return k_range, accuracies

def plot_k_accuracy(k_range, accuracies):
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, accuracies, marker='o')
    plt.xlabel('k')
    plt.ylabel('Accuracy')
    plt.title('KNN: Accuracy vs k')
    plt.xticks(k_range)
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    classification_model, scaler = knn_classification()
    regression_model, X_test, y_test, y_pred = knn_regression()
    k_range, accuracies = find_optimal_k()
    # plot_k_accuracy(k_range, accuracies)  # Uncomment to visualize k optimization