import pandas as pd


def create_rfm(df):

    rfm = pd.DataFrame()

    rfm["CustomerID"] = df["CustomerID"]

    rfm["Recency"] = (
        df["Spending Score (1-100)"].max()
        - df["Spending Score (1-100)"]
    )

    rfm["Frequency"] = 1

    rfm["Monetary"] = (
        df["Annual Income (k$)"]
        * df["Spending Score (1-100)"]
    )

    return rfm