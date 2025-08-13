import numpy as np
import pandas as pd
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False
    print("HDBSCAN not installed. Run: pip install hdbscan")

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

def hdbscan_basic_example():
    if not HDBSCAN_AVAILABLE:
        return None, None, None, None
        
    print("HDBSCAN Clustering Example:")
    print("=" * 40)
    
    X, y_true = create_sample_data()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clusterer = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5)
    y_pred = clusterer.fit_predict(X_scaled)
    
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
    
    # Cluster membership probabilities
    print(f"\nCluster membership probabilities available: {hasattr(clusterer, 'probabilities_')}")
    if hasattr(clusterer, 'probabilities_'):
        print(f"Average membership probability: {clusterer.probabilities_.mean():.4f}")
    
    return clusterer, X, y_true, y_pred

def hdbscan_on_circles():
    if not HDBSCAN_AVAILABLE:
        return None, None, None, None
        
    print("\n\nHDBSCAN on Circles Dataset:")
    print("=" * 40)
    
    X, y_true, _, _ = create_complex_data()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clusterer = hdbscan.HDBSCAN(min_cluster_size=15, min_samples=10)
    y_pred = clusterer.fit_predict(X_scaled)
    
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    n_noise = list(y_pred).count(-1)
    
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    
    if n_clusters > 1 and len(set(y_pred)) > 1:
        ari = adjusted_rand_score(y_true, y_pred)
        silhouette = silhouette_score(X_scaled, y_pred)
        print(f"Adjusted Rand Index: {ari:.4f}")
        print(f"Silhouette Score: {silhouette:.4f}")
    
    return clusterer, X, y_true, y_pred

def hdbscan_on_moons():
    if not HDBSCAN_AVAILABLE:
        return None, None, None, None
        
    print("\n\nHDBSCAN on Moons Dataset:")
    print("=" * 40)
    
    _, _, X, y_true = create_complex_data()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clusterer = hdbscan.HDBSCAN(min_cluster_size=15, min_samples=10)
    y_pred = clusterer.fit_predict(X_scaled)
    
    n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
    n_noise = list(y_pred).count(-1)
    
    print(f"Number of clusters: {n_clusters}")
    print(f"Number of noise points: {n_noise}")
    
    if n_clusters > 1 and len(set(y_pred)) > 1:
        ari = adjusted_rand_score(y_true, y_pred)
        silhouette = silhouette_score(X_scaled, y_pred)
        print(f"Adjusted Rand Index: {ari:.4f}")
        print(f"Silhouette Score: {silhouette:.4f}")
    
    return clusterer, X, y_true, y_pred

def parameter_tuning():
    if not HDBSCAN_AVAILABLE:
        return
        
    print("\n\nHDBSCAN Parameter Tuning:")
    print("=" * 40)
    
    X, y_true = create_sample_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    min_cluster_sizes = [5, 10, 15, 20]
    min_samples_values = [1, 5, 10]
    
    best_ari = -1
    best_params = None
    
    print("Parameter combinations:")
    for min_cluster_size in min_cluster_sizes:
        for min_samples in min_samples_values:
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
            y_pred = clusterer.fit_predict(X_scaled)
            
            n_clusters = len(set(y_pred)) - (1 if -1 in y_pred else 0)
            
            if n_clusters > 1:
                ari = adjusted_rand_score(y_true, y_pred)
                print(f"min_cluster_size={min_cluster_size}, min_samples={min_samples}: {n_clusters} clusters, ARI={ari:.4f}")
                
                if ari > best_ari:
                    best_ari = ari
                    best_params = (min_cluster_size, min_samples)
            else:
                print(f"min_cluster_size={min_cluster_size}, min_samples={min_samples}: {n_clusters} clusters")
    
    if best_params:
        print(f"\nBest parameters: min_cluster_size={best_params[0]}, min_samples={best_params[1]} (ARI={best_ari:.4f})")

def plot_hdbscan_results(X, y_true, y_pred, probabilities=None, title="HDBSCAN Results"):
    if probabilities is not None:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis')
        axes[0].set_title('True Clusters')
        axes[0].set_xlabel('Feature 1')
        axes[0].set_ylabel('Feature 2')
        
        axes[1].scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis')
        axes[1].set_title('HDBSCAN Clusters')
        axes[1].set_xlabel('Feature 1')
        axes[1].set_ylabel('Feature 2')
        
        scatter = axes[2].scatter(X[:, 0], X[:, 1], c=probabilities, cmap='viridis')
        axes[2].set_title('Cluster Membership Probabilities')
        axes[2].set_xlabel('Feature 1')
        axes[2].set_ylabel('Feature 2')
        plt.colorbar(scatter, ax=axes[2])
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis')
        ax1.set_title('True Clusters')
        ax1.set_xlabel('Feature 1')
        ax1.set_ylabel('Feature 2')
        
        ax2.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis')
        ax2.set_title('HDBSCAN Clusters')
        ax2.set_xlabel('Feature 1')
        ax2.set_ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()

def outlier_detection():
    if not HDBSCAN_AVAILABLE:
        return None, None
        
    print("\n\nHDBSCAN for Outlier Detection:")
    print("=" * 40)
    
    X, _ = make_blobs(n_samples=200, centers=1, cluster_std=1.0, random_state=42)
    
    # Add some outliers
    outliers = np.random.uniform(-8, 8, (20, 2))
    X_with_outliers = np.vstack([X, outliers])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_with_outliers)
    
    clusterer = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5)
    labels = clusterer.fit_predict(X_scaled)
    
    n_outliers = list(labels).count(-1)
    print(f"Total points: {len(X_with_outliers)}")
    print(f"Detected outliers: {n_outliers}")
    print(f"Outlier percentage: {(n_outliers/len(X_with_outliers))*100:.1f}%")
    
    # Outlier scores
    if hasattr(clusterer, 'outlier_scores_'):
        print(f"Average outlier score: {clusterer.outlier_scores_.mean():.4f}")
        print(f"Max outlier score: {clusterer.outlier_scores_.max():.4f}")
    
    return X_with_outliers, labels

def cluster_hierarchy():
    if not HDBSCAN_AVAILABLE:
        return
        
    print("\n\nHDBSCAN Cluster Hierarchy:")
    print("=" * 40)
    
    X, _ = create_sample_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clusterer = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5)
    clusterer.fit(X_scaled)
    
    print("Cluster hierarchy information available:")
    print(f"- Single linkage tree: {hasattr(clusterer, 'single_linkage_tree_')}")
    print(f"- Condensed tree: {hasattr(clusterer, 'condensed_tree_')}")
    print(f"- Minimum spanning tree: {hasattr(clusterer, 'minimum_spanning_tree_')}")

if __name__ == "__main__":
    if not HDBSCAN_AVAILABLE:
        print("Please install HDBSCAN to run this example:")
        print("pip install hdbscan")
    else:
        clusterer1, X1, y_true1, y_pred1 = hdbscan_basic_example()
        clusterer2, X2, y_true2, y_pred2 = hdbscan_on_circles()
        clusterer3, X3, y_true3, y_pred3 = hdbscan_on_moons()
        parameter_tuning()
        X_outliers, outlier_labels = outlier_detection()
        cluster_hierarchy()
        
        # Uncomment to visualize results
        # if clusterer1:
        #     plot_hdbscan_results(X1, y_true1, y_pred1, clusterer1.probabilities_, "HDBSCAN on Blobs")