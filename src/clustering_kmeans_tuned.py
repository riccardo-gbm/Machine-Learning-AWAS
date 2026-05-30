import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from data_preprocessing import get_data_for_unsupervised_clustering

def run_kmeans_tuning():
    print("Running KMeans Tuning...")
    X_train, X_test = get_data_for_unsupervised_clustering()
    
    inertias = []
    silhouette_scores = []
    k_range = range(2, 13)
    
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42)
        model.fit(X_train)
        
        # Test evaluation
        test_labels = model.predict(X_test)
        distances = model.transform(X_test)
        test_inertia = (distances.min(axis=1) ** 2).sum()
        
        inertias.append(test_inertia)
        try:
            score = silhouette_score(X_test, test_labels)
        except ValueError:
            score = 0
        silhouette_scores.append(score)
        print(f"k={k}: Test Inertia={test_inertia:.2f}, Test Silhouette={score:.4f}")
        
    # Plot Inertia
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, inertias, marker='o')
    plt.title('KMeans Elbow Plot (Inertia)')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Test Inertia')
    plt.grid(True)
    plt.savefig('artifacts/kmeans_elbow_plot.png')
    plt.close()
    
    # Plot Silhouette
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, silhouette_scores, marker='o', color='green')
    plt.title('KMeans Silhouette Plot')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Test Silhouette Score')
    plt.grid(True)
    plt.savefig('artifacts/kmeans_silhouette_plot.png')
    plt.close()
    
    # Pick optimal K (highest silhouette score)
    optimal_k = k_range[np.argmax(silhouette_scores)]
    print(f"\nOptimal k chosen (based on max Silhouette): {optimal_k}")
    
    # Final Model
    final_model = KMeans(n_clusters=optimal_k, random_state=42)
    final_model.fit(X_train)
    
    test_labels = final_model.predict(X_test)
    distances = final_model.transform(X_test)
    final_inertia = (distances.min(axis=1) ** 2).sum()
    final_silhouette = silhouette_score(X_test, test_labels)
    
    print(f"Final Inertia (test): {final_inertia:.4f}")
    print(f"Final Silhouette Score (test): {final_silhouette:.4f}")
    
    # Save test labels for autoencoder visualization
    np.save('artifacts/kmeans_tuned_labels.npy', test_labels)
    print("Saved final kmeans test labels to artifacts/kmeans_tuned_labels.npy")
    print("-" * 40)

if __name__ == "__main__":
    run_kmeans_tuning()
