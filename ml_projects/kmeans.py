import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score
import matplotlib.pyplot as plt

def create_sample_data():
    X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=42)
    return X, y_true

def kmeans_basic_example():
    print("K-Means Clustering Example:")
    print("=" * 40)
    
    X, y_true = create_sample_data()
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    y_pred = kmeans.fit_predict(X)
    
    ari = adjusted_rand_score(y_true, y_pred)
    silhouette = silhouette_score(X, y_pred)
    
    print(f"Adjusted Rand Index: {ari:.4f}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Inertia (Within-cluster sum of squares): {kmeans.inertia_:.4f}")
    
    print("\nCluster Centers:")
    for i, center in enumerate(kmeans.cluster_centers_):
        print(f"Cluster {i}: ({center[0]:.2f}, {center[1]:.2f})")
    
    return kmeans, X, y_true, y_pred

def find_optimal_k_elbow():
    print("\n\nElbow Method for Optimal K:")
    print("=" * 40)
    
    X, _ = create_sample_data()
    
    k_range = range(1, 11)
    inertias = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        print(f"k={k}: Inertia = {kmeans.inertia_:.4f}")
    
    return k_range, inertias

def find_optimal_k_silhouette():
    print("\n\nSilhouette Method for Optimal K:")
    print("=" * 40)
    
    X, _ = create_sample_data()
    
    k_range = range(2, 11)
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        y_pred = kmeans.fit_predict(X)
        silhouette = silhouette_score(X, y_pred)
        silhouette_scores.append(silhouette)
        print(f"k={k}: Silhouette Score = {silhouette:.4f}")
    
    optimal_k = k_range[np.argmax(silhouette_scores)]
    print(f"\nOptimal k (Silhouette): {optimal_k} with score: {max(silhouette_scores):.4f}")
    
    return k_range, silhouette_scores

def kmeans_on_iris():
    print("\n\nK-Means on Iris Dataset:")
    print("=" * 40)
    
    iris = load_iris()
    X = iris.data
    y_true = iris.target
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    y_pred = kmeans.fit_predict(X_scaled)
    
    ari = adjusted_rand_score(y_true, y_pred)
    silhouette = silhouette_score(X_scaled, y_pred)
    
    print(f"Adjusted Rand Index: {ari:.4f}")
    print(f"Silhouette Score: {silhouette:.4f}")
    
    return kmeans, X_scaled, y_true, y_pred

def plot_clusters(X, y_true, y_pred, centers=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis')
    ax1.set_title('True Clusters')
    ax1.set_xlabel('Feature 1')
    ax1.set_ylabel('Feature 2')
    
    ax2.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis')
    if centers is not None:
        ax2.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=200, linewidths=3)
    ax2.set_title('K-Means Clusters')
    ax2.set_xlabel('Feature 1')
    ax2.set_ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()

def plot_elbow_curve(k_range, inertias):
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, marker='o')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal k')
    plt.xticks(k_range)
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    kmeans, X, y_true, y_pred = kmeans_basic_example()
    k_range_elbow, inertias = find_optimal_k_elbow()
    k_range_silhouette, silhouette_scores = find_optimal_k_silhouette()
    iris_kmeans, X_iris, y_iris_true, y_iris_pred = kmeans_on_iris()
    
    # Uncomment to visualize results
    # plot_clusters(X, y_true, y_pred, kmeans.cluster_centers_)
    # plot_elbow_curve(k_range_elbow, inertias)