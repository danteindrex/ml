import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score
import matplotlib.pyplot as plt

def create_sample_data():
    X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=42)
    return X, y_true

def create_complex_data():
    X1, y1 = make_circles(n_samples=200, factor=0.3, noise=0.1, random_state=42)
    X2, y2 = make_moons(n_samples=200, noise=0.1, random_state=42)
    return X1, y1, X2, y2

def dbscan_basic_example():
    print("DBSCAN Clustering Example:")
    print("=" * 40)
    
    X, y_true = create_sample_data()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    y_pred = dbscan.fit_predict(X_scaled)
    
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    n_noise = list(y_pred).count(-1)
    
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    
    if n_clusters > 1:
        ari = adjusted_rand_score(y_true, y_pred)
        print(f"Adjusted Rand Index: {ari:.4f}")
        
        if len(set(y_pred)) > 1:
            silhouette = silhouette_score(X_scaled, y_pred)
            print(f"Silhouette Score: {silhouette:.4f}")
    
    return dbscan, X, y_true, y_pred

def dbscan_on_circles():
    print("\n\nDBSCAN on Circles Dataset:")
    print("=" * 40)
    
    X, y_true, _, _ = create_complex_data()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    dbscan = DBSCAN(eps=0.3, min_samples=10)
    y_pred = dbscan.fit_predict(X_scaled)
    
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    n_noise = list(y_pred).count(-1)
    
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    
    if n_clusters > 1 and len(set(y_pred)) > 1:
        ari = adjusted_rand_score(y_true, y_pred)
        silhouette = silhouette_score(X_scaled, y_pred)
        print(f"Adjusted Rand Index: {ari:.4f}")
        print(f"Silhouette Score: {silhouette:.4f}")
    
    return dbscan, X, y_true, y_pred

def dbscan_on_moons():
    print("\n\nDBSCAN on Moons Dataset:")
    print("=" * 40)
    
    _, _, X, y_true = create_complex_data()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    dbscan = DBSCAN(eps=0.3, min_samples=10)
    y_pred = dbscan.fit_predict(X_scaled)
    
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    n_noise = list(y_pred).count(-1)
    
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    
    if n_clusters > 1 and len(set(y_pred)) > 1:
        ari = adjusted_rand_score(y_true, y_pred)
        silhouette = silhouette_score(X_scaled, y_pred)
        print(f"Adjusted Rand Index: {ari:.4f}")
        print(f"Silhouette Score: {silhouette:.4f}")
    
    return dbscan, X, y_true, y_pred

def parameter_tuning():
    print("\n\nDBSCAN Parameter Tuning:")
    print("=" * 40)
    
    X, y_true = create_sample_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    eps_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    min_samples_values = [3, 5, 10, 15]
    
    best_ari = -1
    best_params = None
    
    print("Parameter combinations:")
    for eps in eps_values:
        for min_samples in min_samples_values:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            y_pred = dbscan.fit_predict(X_scaled)
            
            n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
            
            if n_clusters > 1:
                ari = adjusted_rand_score(y_true, y_pred)
                print(f"eps={eps}, min_samples={min_samples}: {n_clusters} clusters, ARI={ari:.4f}")
                
                if ari > best_ari:
                    best_ari = ari
                    best_params = (eps, min_samples)
            else:
                print(f"eps={eps}, min_samples={min_samples}: {n_clusters} clusters")
    
    if best_params:
        print(f"\nBest parameters: eps={best_params[0]}, min_samples={best_params[1]} (ARI={best_ari:.4f})")

def plot_dbscan_results(X, y_true, y_pred, title="DBSCAN Results"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis')
    ax1.set_title('True Clusters')
    ax1.set_xlabel('Feature 1')
    ax1.set_ylabel('Feature 2')
    
    scatter = ax2.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis')
    ax2.set_title(f'DBSCAN Clusters\n(Noise points in color -1)')
    ax2.set_xlabel('Feature 1')
    ax2.set_ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()

def outlier_detection():
    print("\n\nDBSCAN for Outlier Detection:")
    print("=" * 40)
    
    X, _ = make_blobs(n_samples=200, centers=1, cluster_std=1.0, random_state=42)
    
    # Add some outliers
    outliers = np.random.uniform(-8, 8, (20, 2))
    X_with_outliers = np.vstack([X, outliers])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_with_outliers)
    
    dbscan = DBSCAN(eps=0.5, min_samples=10)
    labels = dbscan.fit_predict(X_scaled)
    
    n_outliers = list(labels).count(-1)
    print(f"Total points: {len(X_with_outliers)}")
    print(f"Detected outliers: {n_outliers}")
    print(f"Outlier percentage: {(n_outliers/len(X_with_outliers))*100:.1f}%")
    
    return X_with_outliers, labels

if __name__ == "__main__":
    dbscan1, X1, y_true1, y_pred1 = dbscan_basic_example()
    dbscan2, X2, y_true2, y_pred2 = dbscan_on_circles()
    dbscan3, X3, y_true3, y_pred3 = dbscan_on_moons()
    parameter_tuning()
    X_outliers, outlier_labels = outlier_detection()
    
    # Uncomment to visualize results
    # plot_dbscan_results(X1, y_true1, y_pred1, "DBSCAN on Blobs")
    # plot_dbscan_results(X2, y_true2, y_pred2, "DBSCAN on Circles")
    # plot_dbscan_results(X3, y_true3, y_pred3, "DBSCAN on Moons")