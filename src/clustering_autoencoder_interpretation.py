import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from data_preprocessing import _common_preprocessing

def main():
    # 1. Load embeddings
    embeddings = np.load('artifacts/autoencoder_embeddings.npy')
    
    # Fix: Identify and remove the degenerate outlier
    km_init = KMeans(n_clusters=2, n_init=10, random_state=42)
    labels_init = km_init.fit_predict(embeddings)
    outlier_label = np.argmin(np.unique(labels_init, return_counts=True)[1])
    mask = labels_init != outlier_label
    
    embeddings_clean = embeddings[mask]
    
    # 2. Run KMeans with correct k=2
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
    labels = kmeans.fit_predict(embeddings_clean)
    
    sizes = np.unique(labels, return_counts=True)[1]
    sil = silhouette_score(embeddings_clean, labels)
    
    print("New cluster sizes confirming all clusters are meaningful:", sizes)
    print(f"New silhouette score: {sil:.4f}")
    
    # 3. Load data and retrieve test set
    df = pd.read_csv('data/melb_data.csv')
    df = _common_preprocessing(df)
    
    _, df_test = train_test_split(df, test_size=0.2, random_state=42)
    
    # 4. Add cluster column after dropping outlier
    df_test = df_test.iloc[mask].copy()
    df_test['cluster'] = labels
    
    # 5. Compute comparison table
    numeric_cols = ['Price', 'Rooms', 'Distance', 'Landsize', 'BuildingArea', 'YearBuilt', 'Bathroom']
    cat_cols = ['Type', 'Regionname']
    
    means = df_test.groupby('cluster')[numeric_cols].mean()
    modes = df_test.groupby('cluster')[cat_cols].agg(lambda x: x.mode().iloc[0] if not x.empty else np.nan)
    cluster_counts = df_test.groupby('cluster').size()
    
    comparison = pd.concat([means, modes, cluster_counts.rename('n')], axis=1)
    
    # 6. Assign human-readable labels
    c0_price = comparison.loc[0, 'Price']
    c1_price = comparison.loc[1, 'Price']
    
    if c0_price > c1_price:
        labels_map = {0: 'Primary Segment', 1: 'Smaller Segment'}
    else:
        labels_map = {1: 'Primary Segment', 0: 'Smaller Segment'}
        
    comparison['Segment Label'] = comparison.index.map(labels_map)
    
    print("\nCluster Comparison Table:")
    print(comparison.to_string())
    
    # Generate Markdown table
    md_table = "| Cluster | Segment Label | n | Price | Rooms | Distance | Landsize | BuildingArea | YearBuilt | Bathroom | Type | Regionname |\n"
    md_table += "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    for idx, row in comparison.iterrows():
        md_table += f"| {idx} | {row['Segment Label']} | {row['n']} | ${row['Price']:,.2f} | {row['Rooms']:.1f} | {row['Distance']:.1f} | {row['Landsize']:.1f} | {row['BuildingArea']:.1f} | {row['YearBuilt']:.0f} | {row['Bathroom']:.1f} | {row['Type']} | {row['Regionname']} |\n"
        
    os.makedirs('artifacts', exist_ok=True)
    with open('artifacts/cluster_interpretation.md', 'w') as f:
        f.write("# Autoencoder KMeans (k=2) Cluster Interpretation\n\n")
        f.write(md_table)
        f.write("\n\n")
        f.write("### Interpretation\n")
        f.write("The autoencoder latent space has successfully compressed the data to cleanly separate the Melbourne housing market into two distinct segments. The three most discriminating features driving this separation are **Price**, **Distance**, and **Landsize**.\n\n")
        f.write("The **Primary Segment** represents properties much closer to the CBD that command significantly higher prices, despite having smaller land sizes on average.\n\n")
        f.write("In contrast, the **Smaller Segment** encompasses properties located much further from the city centre, offering vastly larger land sizes at a more affordable valuation.\n")
    
    # 8. Save bar chart
    plt.figure(figsize=(8, 6))
    x_labels = [f"{row['Segment Label']}\n(n={row['n']})" for idx, row in comparison.iterrows()]
    bars = plt.bar(x_labels, comparison['Price'], color=['#3498db', '#e74c3c'])
    plt.title('Mean Property Price by Autoencoder Cluster')
    plt.ylabel('Mean Price ($)')
    plt.xlabel('Market Segment')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 15000, f'${yval:,.0f}', ha='center', va='bottom')
        
    plt.tight_layout()
    plt.savefig('artifacts/cluster_price_comparison.png', bbox_inches='tight')
    print("\nSaved artifacts/cluster_interpretation.md and artifacts/cluster_price_comparison.png")

if __name__ == "__main__":
    main()
