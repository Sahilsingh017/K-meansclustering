from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib

ROOT = Path(__file__).resolve().parent
FEATURES = ['Annual Income (k$)', 'Spending Score (1-100)']

def main():
    path = ROOT / 'dataset/Mall_Customers.csv'
    if not path.exists():
        raise SystemExit('Download Mall_Customers.csv from the Kaggle link in README.md and place it in dataset/.')
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=FEATURES).copy()
    X = df[FEATURES]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    for folder in ['outputs', 'models']:
        (ROOT / folder).mkdir(exist_ok=True)
    ks = range(1, 11)
    inertia = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_ for k in ks]
    plt.figure(figsize=(8, 5))
    plt.plot(list(ks), inertia, marker='o')
    plt.xlabel('Number of clusters (K)')
    plt.ylabel('Inertia (WCSS)')
    plt.title('Elbow Method')
    plt.xticks(list(ks))
    plt.tight_layout()
    plt.savefig(ROOT / 'outputs/elbow_method.png', dpi=150)
    plt.close()
    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    df['Cluster'] = model.fit_predict(X_scaled)
    centers = scaler.inverse_transform(model.cluster_centers_)
    plt.figure(figsize=(9, 6))
    for i in range(5):
        group = df[df['Cluster'] == i]
        plt.scatter(group[FEATURES[0]], group[FEATURES[1]], label=f'Cluster {i}')
    plt.scatter(centers[:, 0], centers[:, 1], marker='X', s=180, c='black', label='Centroids')
    plt.xlabel(FEATURES[0]); plt.ylabel(FEATURES[1]); plt.title('Customer Segmentation')
    plt.legend(); plt.tight_layout()
    plt.savefig(ROOT / 'outputs/customer_clusters.png', dpi=150)
    plt.close()
    df.to_csv(ROOT / 'outputs/segmented_customers.csv', index=False)
    summary = df.groupby('Cluster')[FEATURES].agg(['count', 'mean'])
    print(summary.round(2))
    print('Silhouette score:', round(silhouette_score(X_scaled, df['Cluster']), 3))
    joblib.dump({'scaler': scaler, 'model': model, 'features': FEATURES}, ROOT / 'models/kmeans_model.pkl')
    print('Results saved in outputs/ and models/.')

if __name__ == '__main__':
    main()
