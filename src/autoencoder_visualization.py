import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def run_autoencoder_visualization():
    print("Running Autoencoder Embedding Visualization...")
    embeddings_path = 'artifacts/autoencoder_embeddings.npy'
    
    if not os.path.exists(embeddings_path):
        print(f"Error: {embeddings_path} not found. Please run autoencoder baseline first.")
        return
        
    embeddings = np.load(embeddings_path)
    print(f"Loaded embeddings with shape: {embeddings.shape}")
    
    # Check for kmeans labels
    labels_path = 'artifacts/kmeans_tuned_labels.npy'
    if os.path.exists(labels_path):
        print("Found KMeans tuned labels. Using for colors.")
        colors = np.load(labels_path)
        cmap = 'tab10'
    else:
        print("No KMeans labels found. Using embedding magnitude for colors.")
        colors = np.linalg.norm(embeddings, axis=1)
        cmap = 'viridis'
        
    # PCA
    print("Computing PCA projection...")
    pca = PCA(n_components=2)
    pca_proj = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(pca_proj[:, 0], pca_proj[:, 1], c=colors, cmap=cmap, alpha=0.6, s=15)
    plt.colorbar(scatter)
    plt.title('Autoencoder Embeddings - PCA Projection')
    plt.xlabel('PCA 1')
    plt.ylabel('PCA 2')
    plt.savefig('artifacts/autoencoder_pca_projection.png')
    plt.close()
    print("Saved PCA projection to artifacts/autoencoder_pca_projection.png")
    
    # t-SNE
    print("Computing t-SNE projection... (this may take a moment)")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_proj = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(tsne_proj[:, 0], tsne_proj[:, 1], c=colors, cmap=cmap, alpha=0.6, s=15)
    plt.colorbar(scatter)
    plt.title('Autoencoder Embeddings - t-SNE Projection')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.savefig('artifacts/autoencoder_tsne_projection.png')
    plt.close()
    print("Saved t-SNE projection to artifacts/autoencoder_tsne_projection.png")
    
    print("-" * 40)

if __name__ == "__main__":
    run_autoencoder_visualization()
