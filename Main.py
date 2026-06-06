import pandas as pd

from src.data_preprocessing import preprocess_data
from src.rfm_analysis import create_rfm
from src.pca_analysis import perform_pca
from src.clustering import find_clusters
from src.visualization import (
    plot_elbow,
    plot_clusters,
    plot_pca_clusters
)

# Load Data
df, scaled_data = preprocess_data(
    "dataset/Mall_Customers.csv"
)

# RFM Analysis
rfm = create_rfm(df)

# Elbow Method
plot_elbow(scaled_data)

# Clustering
labels, model = find_clusters(
    scaled_data,
    k=5
)

df["Cluster"] = labels

# PCA
pca_data = perform_pca(scaled_data)

df["PCA1"] = pca_data[:, 0]
df["PCA2"] = pca_data[:, 1]

# Visualizations
plot_clusters(df)
plot_pca_clusters(df)

# Cluster Report
report = (
    df.groupby("Cluster")
    .mean(numeric_only=True)
)

report.to_csv(
    "outputs/cluster_report.csv"
)

print("Project Executed Successfully!")