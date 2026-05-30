import os
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from data_preprocessing import get_data_for_unsupervised_clustering

def run_dbscan_baseline():
    print("Running DBSCAN Baseline...")
    X_train, X_test = get_data_for_unsupervised_clustering()
    
    # DBSCAN is transductive, usually we fit on the data we want to cluster.
    # The rules say "use get_data_for_unsupervised_clustering()", which returns train/test.
    # We will cluster the test set as the evaluation set.
    print(f"Clustering X_test shape: {X_test.shape}")
    
    model = DBSCAN(eps=0.5, min_samples=5)
    test_labels = model.fit_predict(X_test)
    
    n_clusters = len(set(test_labels)) - (1 if -1 in test_labels else 0)
    n_noise = list(test_labels).count(-1)
    
    print(f"Estimated number of clusters: {n_clusters}")
    print(f"Estimated number of noise points: {n_noise}")
    
    if n_clusters == 0:
        print("Note: All points are assigned to noise. Parameter `eps` needs tuning.")
    elif n_clusters == 1 and n_noise == 0:
        print("Note: All points are assigned to one cluster. Parameter `eps` needs tuning.")
    
    if n_clusters > 1:
        # Silhouette score excluding noise
        mask = test_labels != -1
        if np.sum(mask) > 1:
            score = silhouette_score(X_test.iloc[mask] if hasattr(X_test, 'iloc') else X_test[mask], test_labels[mask])
            print(f"Test Silhouette Score (excluding noise): {score:.4f}")
        else:
            print("Not enough non-noise points to compute Silhouette Score.")
    else:
        print("Not enough clusters to compute Silhouette Score.")
        
    print("-" * 40)

if __name__ == "__main__":
    run_dbscan_baseline()
