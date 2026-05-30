import os
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from data_preprocessing import get_data_for_unsupervised_clustering

def run_kmeans_baseline():
    print("Running KMeans Baseline...")
    X_train, X_test = get_data_for_unsupervised_clustering()
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    model = KMeans(n_clusters=5, random_state=42)
    model.fit(X_train)
    
    # We print inertia for train data typically or we can evaluate on test
    # "Print inertia and silhouette score on the test set."
    test_labels = model.predict(X_test)
    distances = model.transform(X_test)
    test_inertia = (distances.min(axis=1) ** 2).sum()
    print(f"Test Inertia: {test_inertia:.4f}")
    
    try:
        score = silhouette_score(X_test, test_labels)
        print(f"Test Silhouette Score: {score:.4f}")
    except ValueError as e:
        print(f"Silhouette Score Error: {e}")
        
    print("-" * 40)

if __name__ == "__main__":
    run_kmeans_baseline()
