import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from data_preprocessing import get_data_for_unsupervised_clustering

def run_dbscan_tuning():
    print("Running DBSCAN Tuning...")
    X_train, X_test = get_data_for_unsupervised_clustering()
    
    # Step 1: k-distance plot
    # The rule says n_neighbors=5
    neighbors = NearestNeighbors(n_neighbors=5)
    neighbors_fit = neighbors.fit(X_train)
    distances, indices = neighbors_fit.kneighbors(X_train)
    
    # Sort distances of the 5th nearest neighbor (index 4)
    distances = np.sort(distances[:, 4], axis=0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(distances)
    plt.title('K-Distance Plot (k=5)')
    plt.xlabel('Data Points sorted by distance')
    plt.ylabel('5th Nearest Neighbor Distance')
    plt.grid(True)
    os.makedirs('artifacts', exist_ok=True)
    plt.savefig('artifacts/dbscan_kdistance_plot.png')
    plt.close()
    print("Saved K-Distance plot to artifacts/dbscan_kdistance_plot.png")
    
    # Step 2: Try a few eps values since picking the elbow programmatically is fragile
    print("Testing candidate eps values on X_test:")
    eps_candidates = [0.5, 1.0, 2.0, 2.5]
    
    for eps_val in eps_candidates:
        model = DBSCAN(eps=eps_val, min_samples=5)
        test_labels = model.fit_predict(X_test)
        
        n_clusters = len(set(test_labels)) - (1 if -1 in test_labels else 0)
        n_noise = list(test_labels).count(-1)
        
        print(f"\n--- eps = {eps_val} ---")
        print(f"Number of clusters: {n_clusters}")
        print(f"Number of noise points: {n_noise}")
        
        if n_clusters > 1:
            mask = test_labels != -1
            if np.sum(mask) > 1:
                score = silhouette_score(X_test.iloc[mask] if hasattr(X_test, 'iloc') else X_test[mask], test_labels[mask])
                print(f"Silhouette Score (excluding noise): {score:.4f}")
            else:
                print("Not enough non-noise points for Silhouette Score.")
        else:
            print("Not enough clusters for Silhouette Score.")
            
    print("-" * 40)

if __name__ == "__main__":
    run_dbscan_tuning()
