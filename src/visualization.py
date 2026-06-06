import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def plot_elbow(data):

    wcss = []

    for i in range(1, 11):

        model = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        model.fit(data)

        wcss.append(model.inertia_)

    plt.figure(figsize=(8,5))
    plt.plot(range(1,11), wcss, marker="o")
    plt.xlabel("Clusters")
    plt.ylabel("WCSS")
    plt.title("Elbow Method")
    plt.savefig("outputs/elbow_method.png")
    plt.close()


def plot_clusters(df):

    plt.figure(figsize=(8,5))

    plt.scatter(
        df["Annual Income (k$)"],
        df["Spending Score (1-100)"],
        c=df["Cluster"]
    )

    plt.xlabel("Annual Income")
    plt.ylabel("Spending Score")

    plt.title("Customer Segmentation")

    plt.savefig("outputs/customer_clusters.png")
    plt.close()


def plot_pca_clusters(df):

    plt.figure(figsize=(8,5))

    plt.scatter(
        df["PCA1"],
        df["PCA2"],
        c=df["Cluster"]
    )

    plt.xlabel("PCA1")
    plt.ylabel("PCA2")

    plt.title("PCA Customer Clusters")

    plt.savefig("outputs/pca_clusters.png")
    plt.close()